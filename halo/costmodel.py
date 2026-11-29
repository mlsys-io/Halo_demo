"""Memory factor of the planner's epoch cost (§4.1): the KV-capacity factor kappa_v of T_infer.

The planner keeps the epoch cost T(w, v, S_e) = T_model + rho * T_infer with T_infer = (a|m| + bN) * kappa_v; this module supplies

    kappa_v = T_JY(v; KV, B) / T_JY(v; KV = inf, B) >= 1         how much slower the instances run because the engine's KV cache
                                                                   cannot hold the micro-batch in flight (waves, preemption)

kappa_v = 1 gives the linear model, so nothing changes where the cache is not the limit; kappa_v is also 1 while the estimated
footprint exceeds the cache by less than the estimate's error (FOOTPRINT_ERR, 20 %). rho stays the constant lineage factor
(0.9, ``HALO_RHO`` overrides it). The engine time model T_JY below is used only through this ratio.

The model follows how a continuous-batching engine (vLLM 0.11 V1: ``max_num_seqs``, a paged KV cache, preemption by
recompute, an LRU automatic prefix cache) executes the ``n`` instances of one operator on one GPU:

    T_infer(v, n) = max(T_comp, T_mem) + T_tail + T_recompute
    T_comp = n (P - S_hit + O) * 2 act(m) / F                  tokens processed: prefill misses and generated tokens
    T_mem  = (n O / c) a(m) + n O s(P + O/2),  c = min(n, M, max_num_seqs, KV(m) / (P + O/2))
    T_tail = sqrt(2 ln c) * cv * O * (a + s)                    (the longest of c skewed generations drains alone)

``P`` prompt tokens, ``O`` generated tokens (thinking included), ``S_hit`` prompt tokens found in the prefix cache.
``r_prefill, a, s`` are the engine constants of (model, GPU type); ``KV(m)`` the engine's KV cache in tokens.

Every constant is one per (model, GPU type) or global; none depends on a template.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

BLOCK = 16  # vLLM block size (tokens)

# ---- global constants (calibrated once) -------------------------------------------------------------------------------
CHARS_PER_TOKEN = 4.0          # prompt text -> tokens
GEN_TOKENS = 400.0             # mean generated tokens per call, thinking included (pooled request-weighted mean of engine telemetry: W1 401, W3 348, W7 427)
VISIBLE_FRACTION = 0.2         # visible answer / generated tokens (thinking models generate ~5x their visible text)
DEFAULT_MAX_TOKENS = 1024.0    # engine default (``sampling_defaults`` of halo/engines.py)
FOOTPRINT_ERR = 0.2            # relative error of the estimated KV footprint of the instances in flight (same 20% as lineage.SLACK): kappa's dead band
LENGTH_CV = 0.5                # coefficient of variation of the generation length of one operator (prior)
SQL_FILL = 0.35                # share of a statement's LIMIT rows actually returned (calibrated on W3 prompt telemetry)
UNKNOWN_INPUT_TOKENS = 256.0   # an upstream HTTP / processor result whose size is unknown at plan time
MAX_NUM_SEQS = 1024            # vLLM 0.11 default on H200-class GPUs (see halo/gpu_auto.py)
PREEMPT_RECOMPUTE = 0.5        # share of the over-admitted sequences that are preempted and recompute their prompt


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


# ---- engine constants ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineRates:
    prefill_tok_s: float   # F / (2 act): prompt tokens prefilled per second when compute bound
    flop_per_token: float  # 2 * active parameters
    flops: float           # F: effective FLOP/s of the GPU
    step_s: float          # a: decode step time independent of the batch (weights streamed once per step, scheduling)
    seq_fixed_s: float     # per running sequence and step, independent of its context (sampling, MLP/expert work)
    seq_kv_s_per_tok: float  # per running sequence and step, per token of its context (KV cache read)


@dataclass(frozen=True)
class GpuConstants:
    """Five constants of one GPU type, fitted once on vLLM engine telemetry: the matmul rate and the memory
    bandwidth the engine actually achieves, the fixed step overhead, the per-sequence step cost, the KV-read bandwidth."""
    flops: float       # effective FLOP/s of prefill
    hbm: float         # effective weight-streaming bytes/s of a decode step
    step0_s: float     # fixed part of a decode step
    seq0_s: float      # per sequence and step
    kv_bw: float       # effective KV-read bytes/s


# H200, vLLM 0.11, bf16. F from the prefill-heavy W7s telemetry (fits: Qwen3-14B 30k tok/s, Qwen3-32B 9.6k tok/s; geometric
# mean of 840 and 630 TFLOP/s). The memory-side constants by non-negative least squares (relative error) on the decode-dominated
# prefix_cache_stats windows of the W7 runs: dt = steps (weights/hbm + step0) + gen (seq0 + kv_bytes ctx / kv_bw).
# Held out: W1 and W3.
_H200 = GpuConstants(flops=7.27e14, hbm=2.05e12, step0_s=0.0, seq0_s=0.0724e-3, kv_bw=3.77e12)
# Relative speed of other GPU types (prefill ~ matmul rate, decode ~ HBM bandwidth); only H200 has been measured.
GPU_SCALE: Dict[str, Tuple[float, float]] = {"H200": (1.0, 1.0), "H100": (0.8, 0.7), "A100": (0.32, 0.42)}


def gpu_type() -> str:
    return (os.environ.get("HALO_GPU_TYPE") or "H200").strip().upper()


_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:b|bn|billion)", re.IGNORECASE)


def size_b(model: str) -> float:
    m = _SIZE_RE.search(model or "")
    return float(m.group(1)) if m else 20.0


@lru_cache(maxsize=None)
def engine_rates(model: str, gpu: Optional[str] = None) -> EngineRates:
    """Engine constants of (model, GPU type): the GPU's five constants applied to the model's active parameters, weight bytes
    and KV bytes per token (from its Hugging Face config, ``lineage``)."""
    from . import lineage

    pf, dc = GPU_SCALE.get(gpu or gpu_type(), (1.0, 1.0))
    g = _H200
    act = lineage.active_b(model) * 1e9
    wbytes = lineage.weights_gib(model) * (1 << 30)
    kvb = lineage.kv_bytes_per_token(model)
    return EngineRates(
        prefill_tok_s=g.flops * pf / (2.0 * act),
        flop_per_token=2.0 * act,
        flops=g.flops * pf,
        step_s=wbytes / (g.hbm * dc) + g.step0_s,
        seq_fixed_s=g.seq0_s,
        seq_kv_s_per_tok=kvb / (g.kv_bw * dc),
    )


def kv_tokens(model: str, mem_util: float = 0.9) -> float:
    """KV cache tokens of one engine: ``HALO_KV_CACHE_TOKENS`` if set, else the memory estimate of ``lineage``."""
    from . import lineage

    return float(lineage.estimate_kv_tokens(model, mem_util))


# ---- closed forms -------------------------------------------------------------------------------------------------------
def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def concurrency(n: float, inflight: float, kv: float, prompt: float, out: float, max_seqs: float = MAX_NUM_SEQS) -> float:
    """Sequences the engine runs at once: the instances in flight, ``max_num_seqs``, and what the KV cache holds at the
    mean footprint of a running sequence (its prompt plus half its generation)."""
    fit = kv / max(1.0, prompt + out / 2.0) if kv > 0 else float("inf")
    return max(1.0, min(n, inflight, max_seqs, fit))


def seq_step_at(rates: EngineRates, context: float) -> float:
    """Decode step time one running sequence adds, at ``context`` tokens of KV."""
    return rates.seq_fixed_s + rates.seq_kv_s_per_tok * context


def infer_seconds(rates: EngineRates, n: float, prompt: float, out: float, kv: float, inflight: float,
                  hit_tokens: float = 0.0, cv: float = LENGTH_CV, max_seqs: float = MAX_NUM_SEQS) -> float:
    """T_infer of ``n`` instances of one operator on one GPU (seconds). ``hit_tokens``: prompt tokens per instance that
    are found in the prefix cache."""
    if n <= 0:
        return 0.0
    prompt, out = max(prompt, 1.0), max(out, 0.0)
    miss = max(1.0, prompt - max(0.0, hit_tokens))
    c = concurrency(n, inflight, kv, prompt, out, max_seqs)
    # continuous batching mixes prefill chunks into the decode steps: a step takes the longer of its compute and its memory time
    comp = n * (miss + out) * rates.flop_per_token / rates.flops
    mem = (n * out / c) * rates.step_s + n * out * seq_step_at(rates, prompt + out / 2.0)
    seq = seq_step_at(rates, prompt + out / 2.0)
    tail = math.sqrt(2.0 * math.log(c)) * cv * out * (rates.step_s + seq) if c > 1.0 else 0.0
    # KV contention: more sequences are admitted (prompts fit) than the cache can keep alive while they generate; the
    # engine preempts some and recomputes their prompt.
    admit = max(1.0, min(n, inflight, max_seqs, kv / prompt if kv > 0 else float("inf")))
    recompute = n * PREEMPT_RECOMPUTE * max(0.0, 1.0 - c / admit) * miss / rates.prefill_tok_s
    return max(comp, mem) + tail + recompute


# ---- operator shapes ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OpShape:
    prompt: float       # P: prompt tokens per instance
    sys_hit: float      # prompt tokens shared by every instance of the operator (system prompt, whole blocks)
    out: float          # O: generated tokens (thinking included)
    visible: float      # tokens of the visible answer (what downstream prompts contain)
    chain_prefix: float # prompt tokens shared with the lineage parent's prompt (0 without a parent)
    parent: Optional[str]


def _max_tokens(node: Any) -> float:
    raw = getattr(node, "raw", None) or {}
    val = raw.get("max_tokens")
    if val is None:
        val = (raw.get("sampling_params") or {}).get("max_tokens")
    return float(val) if val is not None else DEFAULT_MAX_TOKENS


def _sql_result_tokens(query: Any, choices: Optional[Sequence[Any]]) -> float:
    """Result size of one statement: its LIMIT times the share of it returned in practice (``SQL_FILL``), else the planner's
    row estimate, times the optimizer's row width from the EXPLAIN already taken for the cost; characters / CHARS_PER_TOKEN."""
    rows, width = None, 64.0
    m = re.search(r"\blimit\s+(\d+)", getattr(query, "sql", "") or "", re.IGNORECASE)
    if m:
        rows = float(m.group(1))
    for ch in choices or ():
        ej = getattr(ch, "explain_json", None)
        try:
            plan = ej[0]["Plan"]
            width = float(plan.get("Plan Width", width))
            if rows is None:
                rows = float(plan.get("Plan Rows", 1))
        except Exception:
            continue
        break
    return max(1.0, (rows or 1.0) * (SQL_FILL if m else 1.0) * width / CHARS_PER_TOKEN)


class LLMCostModel:
    """Per-operator token shapes of one graph (from the planner's sample contexts) and the engine time model."""

    def __init__(self, graph: Any, contexts: Optional[Sequence[Mapping[str, Any]]], n_queries: int, *,
                 micro_batch: Optional[int] = None, plan_choices: Optional[Mapping[Any, Sequence[Any]]] = None,
                 mem_util: float = 0.9, inflight_factor: Optional[float] = None) -> None:
        from .models import is_llm_engine

        self.graph = graph
        self.n_queries = max(1, int(n_queries))
        self.micro_batch = int(micro_batch) if micro_batch else 256
        self.mem_util = mem_util
        self._plan_choices = dict(plan_choices or {})
        self._ctx = list(contexts or [])
        self._is_llm = is_llm_engine
        if inflight_factor is None:
            from .gpu_auto import auto_window_instances, gpu_auto_enabled
            from .steal import gpu_window

            inflight_factor = (auto_window_instances(self.micro_batch) / self.micro_batch if gpu_auto_enabled()
                               else float(gpu_window()))
        self.inflight = max(1.0, inflight_factor * self.micro_batch)
        self._producer: Dict[str, Any] = {}
        for n in graph.nodes.values():
            for o in n.outputs or ():
                self._producer.setdefault(o, n)
        self._shapes: Dict[str, OpShape] = {}
        self._parents = self._lineage_parents()

    # -- lineage structure
    def _lineage_parents(self) -> Dict[str, str]:
        from .lineage import lineage_parents

        deps: Dict[str, list] = {}
        for e in self.graph.edges:
            deps.setdefault(e.target, []).append(e.source)
        return lineage_parents(self.graph.nodes, deps)

    # -- tokens
    def _tok(self, chars: float) -> float:
        return chars / CHARS_PER_TOKEN

    def _input_tokens(self, name: str, depth: int) -> float:
        known = [len(str(c[name])) for c in self._ctx if name in c and c[name] is not None]
        if known:
            return self._tok(sum(known) / len(known))
        prod = self._producer.get(name)
        if prod is None:
            return UNKNOWN_INPUT_TOKENS
        if self._is_llm(prod.engine):
            return self.shape(prod.id, depth + 1).visible
        for q in prod.db_queries or ():
            if name in (q.name,) or name in (prod.outputs or ()):
                return _sql_result_tokens(q, self._plan_choices.get((prod.id, q.name)))
        return UNKNOWN_INPUT_TOKENS

    def shape(self, node_id: str, depth: int = 0) -> OpShape:
        s = self._shapes.get(node_id)
        if s is not None:
            return s
        node = self.graph.nodes[node_id]
        sysp = self._tok(len(node.system_prompt or ""))
        if depth > 32:
            return OpShape(sysp + UNKNOWN_INPUT_TOKENS, 0.0, GEN_TOKENS, GEN_TOKENS * VISIBLE_FRACTION, 0.0, None)
        ins = [self._input_tokens(n, depth) for n in (node.inputs or ())]
        prompt = sysp + sum(ins)
        out = min(_max_tokens(node), GEN_TOKENS)
        vis = out * VISIBLE_FRACTION
        sys_hit = math.floor(sysp / BLOCK) * BLOCK
        parent = self._parents.get(node_id)
        chain = 0.0
        if parent is not None:
            pshape_prompt = self._shape_prompt_only(parent, depth)
            chain = min(prompt, pshape_prompt)
        s = OpShape(prompt, float(sys_hit), out, vis, math.floor(chain / BLOCK) * BLOCK, parent)
        self._shapes[node_id] = s
        return s

    def _shape_prompt_only(self, node_id: str, depth: int) -> float:
        node = self.graph.nodes[node_id]
        return self._tok(len(node.system_prompt or "")) + sum(self._input_tokens(n, depth + 1) for n in (node.inputs or ()))

    # -- time
    def _kv(self, node: Any) -> float:
        from .models import llm_model_key

        return kv_tokens(llm_model_key(node) or node.model or "", self.mem_util)

    def t_infer(self, node: Any, n_eff: Optional[float] = None, hit_chain: float = 0.0, kv: Optional[float] = None,
                inflight: Optional[float] = None) -> float:
        """T_JY(v) in seconds for ``n_eff`` instances (default N) on one GPU of the model's engine; ``hit_chain`` in [0, 1] the
        probability that the lineage parent's prefix is cached; ``kv`` / ``inflight`` override the engine's cache and the window."""
        from .models import llm_model_key

        n = float(self.n_queries if n_eff is None else n_eff)
        s = self.shape(node.id)
        model = llm_model_key(node) or node.model or ""
        hit = s.sys_hit * (1.0 - 1.0 / max(n, 1.0)) + hit_chain * max(0.0, s.chain_prefix - s.sys_hit)
        return infer_seconds(engine_rates(model), n, s.prompt, s.out, self._kv(node) if kv is None else kv,
                             self.inflight if inflight is None else inflight, hit)

    def kappa(self, node: Any, n_eff: Optional[float] = None) -> float:
        """kappa_v >= 1: T_JY of v with the engine's KV cache over T_JY with a cache that holds everything, both with the
        window the processor admits to one engine (the micro-batch). Exactly 1.0 unless the estimated footprint of the
        micro-batch in flight exceeds the cache by more than the estimate's own error FOOTPRINT_ERR:
        (1 + FOOTPRINT_ERR) * KV / (P + O/2) >= min(N, B, max_num_seqs) gives 1.0. Inside that band the overflow is within
        the error of P and O (prior O = 400, the measured mean of an operator can be 2x that), and acting on it only breaks
        ties of the epoch DP (W6 at N=256: a 2.4 s surcharge moved the heaviest stage-2 operator behind stolen work, +32 %)."""
        n = float(self.n_queries if n_eff is None else n_eff)
        s = self.shape(node.id)
        kv = self._kv(node)
        if kv <= 0 or (1.0 + FOOTPRINT_ERR) * kv / max(1.0, s.prompt + s.out / 2.0) >= min(n, self.inflight, MAX_NUM_SEQS):
            return 1.0
        base = self.t_infer(node, n, 0.0, kv=float("inf"))
        if base <= 0:
            return 1.0
        return max(1.0, self.t_infer(node, n, 0.0) / base)
