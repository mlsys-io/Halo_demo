"""Prefix-reuse experiment switches: KV-cache emulation, prefix caching off, and memory-aware lineage reuse.

Every switch is off by default and, when off, nothing in this module is read by a run (the callers test the switch
first), so a run is byte-for-byte what it was before this module existed.

* ``HALO_KV_CACHE_TOKENS=<n>``: every vLLM engine gets a KV cache of ``n`` tokens (``num_gpu_blocks_override`` =
  ceil(n / block size); ``max_model_len`` is lowered to ``n`` when ``n`` is smaller). It emulates a GPU with less memory,
  for Halo and OpWise alike.
* ``HALO_PREFIX_CACHING=0``: vLLM automatic prefix caching off in those engines (what reuse is worth at most).
* ``HALO_LINEAGE=1``: *lineage-ordered dispatch* (prefix-reuse experiment; the planner is untouched):
  the instances of a child operator are dispatched before the undispatched instances of its parent on the same GPU,
  and a child instance goes to the GPU that ran its parent instance. The number of instances a GPU holds in flight is
  limited to what its KV cache can run at once (``kv tokens / (prompt + expected output / 2)`` per instance, plus 20%
  estimation slack) only while the default dispatch would put more than that in flight (then the engine's FIFO queue
  fills with parents and a child waits behind them with its parent's prefix evicted) and only while the cost model
  (``net_benefit``) says that the prefill time saved by the reuse exceeds the decode throughput the limit costs. A GPU
  whose KV cache holds the whole micro-batch is never held back.

Prompt sizes are estimated from characters (``HALO_LINEAGE_CHARS_PER_TOKEN``, default 4.0); an input that is not known at
planning time (an upstream output) counts ``HALO_LINEAGE_OUT_TOKENS`` (default 256) tokens, an operator's output the mean
of its finished instances (before any finished: the template's ``max_tokens`` or that default). KV size without a cap: GPU
memory (``HALO_GPU_MEM_GIB``, default 141, H200) x the engine's memory fraction (0.9) minus the weights minus 3 GiB of
activation memory, divided by the model's KV bytes per token (from its Hugging Face config); the estimate is within 3% of the
sizes vLLM reported on the H200 for Qwen3-14B (628,592 tokens), Qwen3-32B (252,128) and gpt-oss-20b (2,384,432).
"""

from __future__ import annotations

import functools
import math
import os
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .utils import env_flag

BLOCK_SIZE = 16  # vLLM 0.11 default block size of the KV cache


# ---- switches ------------------------------------------------------------------------------------------------
def kv_cache_cap_tokens() -> Optional[int]:
    """``HALO_KV_CACHE_TOKENS`` (tokens per engine) or None."""
    raw = (os.environ.get("HALO_KV_CACHE_TOKENS") or "").strip()
    if not raw:
        return None
    value = int(float(raw))
    if value <= 0:
        raise ValueError(f"HALO_KV_CACHE_TOKENS must be positive (got {raw!r}).")
    return value


def prefix_caching_disabled() -> bool:
    """``HALO_PREFIX_CACHING=0`` (also false/off/no): vLLM automatic prefix caching off."""
    raw = (os.environ.get("HALO_PREFIX_CACHING") or "").strip().lower()
    return raw in ("0", "false", "off", "no")


def lineage_enabled() -> bool:
    return env_flag("HALO_LINEAGE", False)


def lineage_dispatch_on() -> bool:
    """Lineage-ordered dispatch (``HALO_LINEAGE=1``)."""
    return lineage_enabled()


def engine_overrides_active() -> bool:
    return kv_cache_cap_tokens() is not None or prefix_caching_disabled()


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def chars_per_token() -> float:
    return max(0.5, _env_float("HALO_LINEAGE_CHARS_PER_TOKEN", 4.0))


def default_out_tokens() -> float:
    return max(0.0, _env_float("HALO_LINEAGE_OUT_TOKENS", 256.0))


# Estimation slack of the in-flight limit: the limit is the batch the KV cache can run at once times (1 + SLACK). It covers the
# error of the character-based token estimates and keeps the engine from idling for want of the next instance; instances above
# the engine's own capacity only wait in its queue. A constant of the cost model, not tuned on measurements.
SLACK = 0.2

# Engine rates of the cost model (Hopper-class GPU): HBM bandwidth and matmul rate actually achieved. Fitted on the per-window
# telemetry (prefix_cache_stats: prefilled / generated tokens against in-flight instances) of the prefix-reuse runs: Qwen3-14B 30k prefill
# tok/s and 6.9 ms decode step overhead, Qwen3-32B 9.6k and 10.8 ms (this rate model: 20k / 7.4 ms and 8.7k / 16 ms).
HBM_BYTES_PER_S = 4.0e12
MATMUL_FLOPS_PER_S = 6.0e14


# ---- engine arguments (switches 1 and 2) -----------------------------------------------------------------------------
def engine_kwargs_with_overrides(
    kwargs: Mapping[str, Any], max_model_len_fn: Callable[[Optional[int]], int], model: Optional[str] = None
) -> Dict[str, Any]:
    """vLLM engine kwargs with the experiment switches applied. ``max_model_len_fn(override)`` returns the
    ``max_model_len`` the engine would have (the model's own, or the one in ``kwargs``). vLLM splits the blocks evenly
    among a model's KV cache groups (one per attention type: gpt-oss-20b has full and sliding-window layers, two groups),
    so the override is ceil(cap / block size) blocks per group: every model gets ``cap`` tokens."""
    out = dict(kwargs)
    cap = kv_cache_cap_tokens()
    if cap is not None:
        out["num_gpu_blocks_override"] = int(math.ceil(cap / BLOCK_SIZE)) * kv_cache_groups(model)
        mml = int(max_model_len_fn(out.get("max_model_len")))
        if cap < mml:
            out["max_model_len"] = cap
    if prefix_caching_disabled():
        out["enable_prefix_caching"] = False
    return out


@functools.lru_cache(maxsize=None)
def kv_cache_groups(model: Optional[str]) -> int:
    """Number of vLLM KV cache groups of ``model``: the distinct attention types of its layers (``layer_types`` of the
    HF config, e.g. full_attention and sliding_attention for gpt-oss), 1 without them or without a config."""
    if not model:
        return 1
    try:
        from transformers import AutoConfig

        types = getattr(AutoConfig.from_pretrained(model), "layer_types", None)
        return max(1, len(set(types))) if types else 1
    except Exception:
        return 1


def effective_kv_tokens(engine: Any, model: Optional[str] = None) -> Optional[int]:
    """KV cache size in tokens that vLLM actually allocated, per KV cache group (best effort; None if unavailable)."""
    for path in (("_llm", "vllm_config"), ("_engine", "llm_engine", "vllm_config")):
        obj = engine
        try:
            for attr in path:
                obj = getattr(obj, attr)
            cc = obj.cache_config
            return (int(cc.num_gpu_blocks) // kv_cache_groups(model)) * int(cc.block_size)
        except Exception:
            continue
    return None


# ---- KV size and prompt-size estimates ----------------------------------------------------------------------------
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:b|bn|billion)", re.IGNORECASE)


def _size_b(model: str) -> float:
    m = _SIZE_RE.search(model or "")
    return float(m.group(1)) if m else 20.0


@functools.lru_cache(maxsize=None)
def kv_bytes_per_token(model: str) -> float:
    """Bytes of KV cache per token: layers x 2 x kv heads x head dim x 2 bytes (bf16), from the model's config; without a
    config 10 KB per billion parameters."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model)
        layers = int(cfg.num_hidden_layers)
        heads = int(getattr(cfg, "num_attention_heads"))
        kv_heads = int(getattr(cfg, "num_key_value_heads", None) or heads)
        head_dim = int(getattr(cfg, "head_dim", None) or int(cfg.hidden_size) // heads)
        return float(layers * 2 * kv_heads * head_dim * 2)
    except Exception:
        return 10_000.0 * _size_b(model)


@functools.lru_cache(maxsize=None)
def weights_gib(model: str) -> float:
    """Weights in GiB: 2 bytes per parameter (bf16), 0.6 for a quantised checkpoint (gpt-oss: mxfp4)."""
    size = _size_b(model)
    per = 0.6 if "gpt-oss" in (model or "").lower() else 2.0
    return size * 1e9 * per / (1 << 30)


def estimate_kv_tokens(model: str, mem_util: float = 0.9) -> int:
    """KV cache tokens of one engine of ``model``: the cap if ``HALO_KV_CACHE_TOKENS`` is set, else the memory estimate."""
    cap = kv_cache_cap_tokens()
    if cap is not None:
        return cap
    gib = _env_float("HALO_GPU_MEM_GIB", 141.0)
    free_gib = gib * mem_util - weights_gib(model) - 3.0
    return max(0, int(free_gib * (1 << 30) / kv_bytes_per_token(model)))


def estimate_prompt_tokens(
    system_prompt: str | None,
    inputs: Sequence[str],
    ctx: Mapping[str, Any] | None,
) -> float:
    """Prompt tokens of one instance: (system prompt + input values) characters / chars per token; an input missing from
    ``ctx`` (an upstream output not produced yet) counts ``HALO_LINEAGE_OUT_TOKENS``."""
    cpt = chars_per_token()
    tokens = len(system_prompt or "") / cpt
    for name in inputs:
        if ctx is not None and name in ctx and ctx[name] is not None:
            tokens += len(str(ctx[name])) / cpt
        else:
            tokens += default_out_tokens()
    return tokens


# ---- engine cost model (per-instance prefill and decode time) --------------------------------------------------
def active_b(model: str) -> float:
    """Parameters read per token, in billions: the active ones for a mixture of experts (gpt-oss-20b: 3.6B)."""
    return 3.6 if "gpt-oss" in (model or "").lower() else _size_b(model)


def prefill_tokens_per_s(model: str) -> float:
    """Prompt tokens an engine prefills per second (matmul bound: 2 FLOPs per active parameter and token)."""
    return MATMUL_FLOPS_PER_S / (2.0 * active_b(model) * 1e9)


def decode_step_overhead_s(model: str) -> float:
    """Seconds of a decode step that do not depend on the batch (weights streamed from HBM once per step). A step of ``b``
    sequences takes this plus ``b`` times the KV read of one sequence, so a sequence's decode time per token is
    ``a / b + c``: the batch only amortizes ``a``."""
    return weights_gib(model) * (1 << 30) / HBM_BYTES_PER_S


def net_benefit(model: str, kv_tokens: float, prompt: float, out: float, instances: float, window: float) -> Tuple[float, float]:
    """(gain, loss) in GPU seconds per instance of holding the instances in flight on one GPU to ``window`` while the
    default dispatch would put ``instances`` in flight.
    gain: prefill time of the parent prefix (``prompt`` tokens) that the child finds cached. The cache keeps the chain state
    (prompt + output) of every instance in flight, so the share found is min(1, kv / (in flight x (prompt + out))): the
    default's share at ``instances``, the limited one at ``window``.
    loss: decode time. An engine runs at most ``kv / (prompt + out / 2)`` sequences at once (the mean footprint of a
    running sequence); the decode batch is the smaller of that and the instances in flight, and a sequence's decode takes
    ``out * a / batch`` of weight streaming."""
    prompt, out = max(prompt, 1.0), max(out, 0.0)
    state = prompt + out
    h_def = min(1.0, kv_tokens / (max(instances, 1.0) * state))
    h_lim = min(1.0, kv_tokens / (max(window, 1.0) * state))
    gain = (h_lim - h_def) * prompt / prefill_tokens_per_s(model)
    run = max(1.0, kv_tokens / (prompt + out / 2.0))
    a = decode_step_overhead_s(model)
    loss = out * a * (1.0 / min(max(window, 1.0), run) - 1.0 / min(max(instances, 1.0), run))
    return gain, max(0.0, loss)


# ---- lineage pairs ---------------------------------------------------------------------------------------------
def extends(parent: Any, child: Any) -> bool:
    """Does ``child``'s prompt start with ``parent``'s? Same model, same system prompt, and the child's inputs begin with the
    parent's inputs in the same order (Halo renders inputs in declaration order after the system prompt)."""
    from .models import llm_model_key

    if (llm_model_key(parent) or "") != (llm_model_key(child) or ""):
        return False
    if (parent.system_prompt or "").strip() != (child.system_prompt or "").strip():
        return False
    pi, ci = list(parent.inputs or ()), list(child.inputs or ())
    return bool(pi) and len(ci) >= len(pi) and ci[: len(pi)] == pi


def lineage_parents(nodes: Mapping[str, Any], dependencies: Mapping[str, Sequence[str]]) -> Dict[str, str]:
    """child id -> the dependency whose prompt the child's prompt extends (the one with the longest prompt, plan-stable
    tie-break by id). Only LLM operators."""
    from .models import is_llm_engine

    out: Dict[str, str] = {}
    for cid, deps in dependencies.items():
        child = nodes.get(cid)
        if child is None or not is_llm_engine(child.engine):
            continue
        best: Tuple[int, str] | None = None
        for pid in deps:
            parent = nodes.get(pid)
            if parent is None or not is_llm_engine(parent.engine) or not extends(parent, child):
                continue
            cand = (-len(parent.inputs or ()), pid)
            if best is None or cand < best:
                best = cand
        if best is not None:
            out[cid] = best[1]
    return out


class LineageDispatch:
    """Coordinator-side state of lineage-ordered dispatch. Pure bookkeeping: the processor asks it for ordering keys,
    in-flight limits and home GPUs, and tells it what it dispatched."""

    def __init__(self, nodes: Mapping[str, Any], dependencies: Mapping[str, Sequence[str]],
                 kv_tokens_fn: Callable[[str], float]) -> None:
        self.parent_of = lineage_parents(nodes, dependencies)
        self.children_of: Dict[str, List[str]] = {}
        for c, p in self.parent_of.items():
            self.children_of.setdefault(p, []).append(c)
        self.kv_tokens_fn = kv_tokens_fn
        self.resident: Dict[Tuple[str, int], Tuple[str, float]] = {}  # (lineage operator, instance) -> (gpu, footprint tokens)
        self.resident_tokens: Dict[str, float] = {}
        self.home: Dict[Tuple[str, int], str] = {}  # (parent op, instance) -> gpu that ran it
        self.stats = {"capped": 0, "fits": 0, "unprofitable": 0, "child_first": 0, "home_hits": 0, "home_misses": 0}

    # -- ordering
    def is_parent(self, nid: str) -> bool:
        return nid in self.children_of

    def is_child(self, nid: str) -> bool:
        return nid in self.parent_of

    def active_parent(self, nid: str, undispatched_left: Callable[[str], bool],
                      serving: Callable[[str], Sequence[str]]) -> str | None:
        """The parent of ``nid`` if it still has instances to dispatch on a GPU that also serves ``nid``."""
        p = self.parent_of.get(nid)
        if p is None or not undispatched_left(p):
            return None
        if not set(serving(nid)) & set(serving(p)):
            return None
        return p

    def rank(self, nid: str, undispatched_left: Callable[[str], bool],
             serving: Callable[[str], Sequence[str]]) -> Tuple[str, int]:
        """(chain root, steps below it): the root is the topmost ancestor of ``nid`` that is still active. A child sorts
        right before its root's position, deeper descendants before shallower ones."""
        steps, cur = 0, nid
        while True:
            p = self.active_parent(cur, undispatched_left, serving)
            if p is None:
                return cur, -steps
            cur, steps = p, steps + 1

    # -- limit of the instances in flight on a GPU
    def _purge(self, finished: Callable[[str, int], bool]) -> None:
        for key in [k for k in self.resident if finished(k[0], k[1])]:
            wid, tok = self.resident.pop(key)
            self.resident_tokens[wid] = max(0.0, self.resident_tokens.get(wid, 0.0) - tok)

    def room(self, nid: str, wid: str, model: str, prompt: float, out: float, ready: int, inflight: int,
             finished: Callable[[str, int], bool]) -> int | None:
        """Instances of parent operator ``nid`` that may be dispatched to ``wid`` now, None for no limit.
        An instance in flight holds ``prompt + out / 2`` KV tokens on average (``footprint``), a GPU's KV cache
        ``(1 + SLACK) x kv`` of them. No limit while the resident instances and the ``ready`` ones of this operator fit
        (the default would not evict anything). Otherwise the limit is what is left of the budget, if the cost model
        says the reuse pays more than the limit costs (``net_benefit``); an idle GPU always takes one instance."""
        self._purge(finished)
        foot = max(1.0, prompt + out / 2.0)
        kv = float(self.kv_tokens_fn(model))
        budget = (1.0 + SLACK) * kv
        used = self.resident_tokens.get(wid, 0.0)
        if used + ready * foot <= budget:
            self.stats["fits"] += 1
            return None
        gain, loss = net_benefit(model, kv, prompt, out, used / foot + ready, budget / foot)
        if gain <= loss:
            self.stats["unprofitable"] += 1
            return None
        room = int((budget - used) // foot)
        return max(room, 1 if inflight <= 0 else 0)

    # -- bookkeeping
    def note_dispatch(self, nid: str, idxs: Sequence[int], wid: str, tokens: Sequence[float]) -> None:
        """``tokens``: the footprint of each instance dispatched (prompt + expected output / 2)."""
        if nid in self.children_of or nid in self.parent_of:
            for idx, tok in zip(idxs, tokens):
                self.resident[(nid, idx)] = (wid, tok)
                self.resident_tokens[wid] = self.resident_tokens.get(wid, 0.0) + tok
        if nid in self.children_of:
            for idx in idxs:
                self.home[(nid, idx)] = wid
        p = self.parent_of.get(nid)
        if p is not None:
            for idx in idxs:
                entry = self.resident.pop((p, idx), None)
                if entry is not None:
                    self.resident_tokens[entry[0]] = max(0.0, self.resident_tokens.get(entry[0], 0.0) - entry[1])
                home = self.home.get((p, idx))
                if home is not None:
                    self.stats["home_hits" if home == wid else "home_misses"] += 1

    def home_of(self, nid: str, idx: int) -> str | None:
        """The GPU that ran the parent instance of (``nid``, ``idx``), if any."""
        p = self.parent_of.get(nid)
        return self.home.get((p, idx)) if p is not None else None
