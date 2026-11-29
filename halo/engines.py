from __future__ import annotations

import atexit
import dataclasses
import functools
import importlib
import inspect
import itertools
import logging
import os
import queue
import threading
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Protocol, Sequence
import time

from . import lifespan
from . import lineage as _lineage
from .models import Node

LOGGER = logging.getLogger(__name__)


class LLMEngine(Protocol):
    def generate(self, prompt: "ChatPrompt", *, label: str | None = None, **kwargs: Any) -> str: ...
    def generate_batch(
        self, prompts: Sequence["ChatPrompt"], *, label: str | None = None, **kwargs: Any
    ) -> List[str]: ...


def _shutdown_engine(engine: Any) -> None:
    """Explicitly release an engine that supports it.

    SGLang keeps GPU memory in scheduler subprocesses, so dropping the reference
    is not enough; vLLM engines have no ``shutdown`` and are left to garbage
    collection as before.
    """
    shutdown = getattr(engine, "shutdown", None)
    if not callable(shutdown):
        return
    try:
        shutdown()
    except Exception:
        LOGGER.warning("Failed to shut down %s", type(engine).__name__, exc_info=True)


@dataclass(slots=True)
class EngineProvider:
    """Caches LLMEngine instances keyed by a customizable function."""

    factory: Callable[[Node], LLMEngine]
    cache_key_fn: Callable[[Node], Any] = field(default=lambda node: (node.engine, node.model))
    _cache: Dict[Any, LLMEngine] = field(init=False, default_factory=dict)

    def resolve(
        self,
        node: Node,
        *,
        on_initialize: Callable[[float], None] | None = None,
    ) -> LLMEngine:
        key = self.cache_key_fn(node)
        if key not in self._cache:
            start = time.perf_counter()
            lifespan.mark("engine_init_begin", model=node.model, engine=node.engine)
            engine = self.factory(node)
            init_duration = time.perf_counter() - start
            lifespan.mark("engine_init_end", model=node.model, engine=node.engine, dur=init_duration)
            self._cache[key] = engine
            if on_initialize is not None:
                on_initialize(init_duration)
        return self._cache[key]

    def clear_cache(self) -> None:
        """Evict all cached engines (model switch / worker close), shutting down those that support it."""
        engines = list(self._cache.items())
        self._cache.clear()
        for key, engine in engines:
            fields = {"engine": key[0], "model": key[1]} if isinstance(key, tuple) and len(key) == 2 else {"key": key}
            lifespan.mark("engine_shutdown_begin", **fields)
            _shutdown_engine(engine)
            lifespan.mark("engine_shutdown_end", **fields)


# ---- chat requests ------------------------------------------------------------------------------
#
# Every LLM operator is a chat request: ``system`` + ``user`` message. ``vllm serve`` renders such a request
# (default settings) into the prompt the engine sees and turns the generation into ``message.content``; the
# baselines call it that way, and Halo's engines do the same. Everything that depends on the model lives here:
# :func:`render_chat_prompt` (prompt side, called by the executor) and :func:`completion_text` (output side,
# called by the engines).

_CHAT_LOCK = threading.Lock()
_CHAT_TOKENIZERS: Dict[str, Any] = {}
_CHAT_SAMPLING: Dict[str, Dict[str, Any]] = {}


class ChatPrompt(str):
    """A rendered chat request. As a ``str`` it is the prompt text (the template output for Qwen3, the decoded
    harmony conversation for gpt-oss), so code that treats prompts as strings keeps working; the engines use
    ``token_ids`` (what ``vllm serve`` submits to its engine), ``sampling`` (the model's generation_config defaults
    ``vllm serve`` keeps for requests that leave a field out) and ``harmony`` (output parsing)."""

    def __new__(cls, text: str, token_ids: Sequence[int], harmony: bool = False,
                sampling: Mapping[str, Any] | None = None,
                messages: Sequence[Mapping[str, str]] = ()) -> "ChatPrompt":
        obj = super().__new__(cls, text)
        obj.messages = tuple(dict(m) for m in messages)  # the request messages (for tests and logs)
        obj.token_ids = tuple(token_ids)
        obj.harmony = bool(harmony)
        obj.sampling = dict(sampling or {})
        return obj

    def __reduce__(self) -> Any:
        return (ChatPrompt, (str(self), self.token_ids, self.harmony, self.sampling, self.messages))


def _chat_tokenizer(model: str) -> Any:
    with _CHAT_LOCK:
        tok = _CHAT_TOKENIZERS.get(model)
        if tok is None:
            from vllm.transformers_utils.tokenizer import get_tokenizer

            tok = _CHAT_TOKENIZERS[model] = get_tokenizer(model)
        return tok


@functools.lru_cache(maxsize=None)
def _is_harmony_model(model: str) -> bool:
    """``OpenAIServingChat.use_harmony``: ``hf_config.model_type == "gpt_oss"``."""
    from transformers import AutoConfig

    return getattr(AutoConfig.from_pretrained(model), "model_type", None) == "gpt_oss"


def _serve_sampling_defaults(model: str) -> Dict[str, Any]:
    """``ModelConfig.get_diff_sampling_param()`` of ``vllm serve`` (``generation_config="auto"``): the non-default values of the
    model's generation_config.json among repetition_penalty, temperature, top_k, top_p, min_p and max_new_tokens (as ``max_tokens``).
    ``OpenAIServingChat`` keeps them as ``default_sampling_params``; a request field that is set wins over them, a field the
    request leaves out takes them (``ChatCompletionRequest.to_sampling_params``), and ``max_tokens`` is clamped by them
    (``get_max_tokens``). The harmony stop tokens that ``OpenAIServingChat.__init__`` appends to the defaults are not read by the
    chat endpoint (protocol.py passes the request's own empty ``stop_token_ids``); generation ends at the EOS ids of
    generation_config.json, as in ``LLM``."""
    with _CHAT_LOCK:
        cached = _CHAT_SAMPLING.get(model)
    if cached is not None:
        return cached
    from vllm.transformers_utils.config import try_get_generation_config

    out: Dict[str, Any] = {}
    gen = try_get_generation_config(model, trust_remote_code=False)
    diff = gen.to_diff_dict() if gen is not None else {}
    for name in ("repetition_penalty", "temperature", "top_k", "top_p", "min_p", "max_new_tokens"):
        if diff.get(name) is not None:
            out["max_tokens" if name == "max_new_tokens" else name] = diff[name]
    with _CHAT_LOCK:
        _CHAT_SAMPLING[model] = out
    return out


@functools.lru_cache(maxsize=None)
def _serve_max_model_len(model: str, override: int | None) -> int:
    """``max_model_len`` of the server for ``model``: the ``--max-model-len`` given (``override``) or the one derived from the
    model's config (what ``vllm serve <model>`` uses by default)."""
    from vllm.config import ModelConfig

    return int(ModelConfig(model=model, max_model_len=override).max_model_len)


def render_chat_prompt(model: str, system: str | None, user: str) -> ChatPrompt:
    """The prompt ``vllm serve`` 0.11.0 builds for a chat completion of ``model`` with messages
    ``[system, user]`` (the system message is left out when ``system`` is None) and default settings."""
    messages = ([{"role": "system", "content": system}] if system is not None else []) + [
        {"role": "user", "content": user}
    ]
    if _is_harmony_model(model):
        # OpenAIServingChat._make_request_with_harmony (serving_chat.py): default system message (reasoning effort
        # unset, no tools, today's date), empty developer message, then the request messages; token ids go to the engine.
        from vllm.entrypoints.harmony_utils import (
            get_developer_message,
            get_encoding,
            get_system_message,
            parse_chat_input,
            render_for_completion,
        )

        msgs = [
            get_system_message(reasoning_effort=None, browser_description=None, python_description=None),
            get_developer_message(tools=None),
        ]
        for message in messages:
            msgs.extend(parse_chat_input(message))
        ids = render_for_completion(msgs)
        text = get_encoding().decode_utf8(ids)
        return ChatPrompt(text, ids, harmony=True, sampling=_serve_sampling_defaults(model), messages=messages)
    # OpenAIServing._preprocess_chat: apply_hf_chat_template(add_generation_prompt=True, no chat_template_kwargs), then
    # tokenization with add_special_tokens=False (``ChatCompletionRequest.add_special_tokens`` defaults to False).
    tok = _chat_tokenizer(model)
    text = tok.apply_chat_template(
        messages,
        tools=None,
        chat_template=tok.chat_template,
        tokenize=False,
        add_generation_prompt=True,
        continue_final_message=False,
        documents=None,
    )
    ids = tok(text, add_special_tokens=False).input_ids
    return ChatPrompt(text, ids, harmony=False, sampling=_serve_sampling_defaults(model), messages=messages)


def engine_input(prompt: ChatPrompt) -> Dict[str, Any]:
    """What the engine's ``generate`` receives for ``prompt``: the token ids ``vllm serve`` submits."""
    return {"prompt_token_ids": list(prompt.token_ids)}


def completion_text(prompt: ChatPrompt, completion: Any) -> str:
    """The text Halo parses for one request: ``message.content`` of the chat endpoint (the final channel of a
    harmony generation, the whole text otherwise: no reasoning parser is configured)."""
    if prompt.harmony:
        from openai_harmony import HarmonyError
        from vllm.entrypoints.harmony_utils import parse_chat_output

        try:
            _, content, _ = parse_chat_output(list(completion.token_ids))
        except HarmonyError as exc:
            # A malformed message header in the generation (seen: a doubled recipient, ``final to=DB to=DB``). The chat
            # endpoint has no message for it (vllm serve answers the request with an error); the request gets no content,
            # as a generation that stops before its final message, and the rest of the batch goes on.
            LOGGER.warning("harmony parse error, no content for this request: %s", exc)
            lifespan.mark("harmony_parse_error", error=str(exc)[:200], n_tokens=len(completion.token_ids))
            return ""
        return (content or "").strip()
    return completion.text.strip()


def sampling_seed_base() -> int | None:
    """``HALO_SAMPLING_SEED``: a fixed base seed for comparisons whose rows must process identical generations (Table 4:
    every scheduler of a cell runs with the same base). Each request's seed is derived from the base and the prompt's
    token ids, so a prompt gets the same seed whatever the schedule or batch. Unset (default): vLLM's own randomness."""
    raw = os.environ.get("HALO_SAMPLING_SEED", "").strip()
    return int(raw) if raw else None


def prompt_seed(base: int, token_ids: Sequence[int]) -> int:
    """Per-request seed: CRC-32 of the prompt's token ids, started from the base (stable across processes and runs)."""
    data = b"".join(int(t).to_bytes(4, "little", signed=False) for t in token_ids)
    return zlib.crc32(data, base & 0xFFFFFFFF) & 0x7FFFFFFF


class _SamplingTable:
    """SamplingParams per request, built as ``vllm serve`` builds them for a chat request.

    ``explicit`` are the request's own fields (Halo's temperature, top_p, max_tokens and the node's ``sampling_params``): they win.
    A field the request leaves out comes from the model's generation_config (``ChatPrompt.sampling``). ``max_tokens`` is
    ``get_max_tokens`` of vLLM 0.11.0: the smallest of ``max_model_len - prompt_len``, the request's ``max_tokens`` and the
    generation_config's ``max_new_tokens``. Variants are cached."""

    def __init__(self, sampling_cls: Any, explicit: Mapping[str, Any], model: str | None = None,
                 max_model_len: int | None = None) -> None:
        self._cls = sampling_cls
        self._explicit = dict(explicit)
        self._model = model
        self._max_model_len = max_model_len
        self._engine_max_len: int | None = None
        self._variants: Dict[Any, Any] = {}
        self._seed_base = sampling_seed_base()

    def set_engine_max_model_len(self, value: Any) -> None:
        """The engine's own ``model_config.max_model_len`` (the value ``vllm serve`` uses for the same model and
        engine arguments); when known, no extra ``ModelConfig`` is built in the worker."""
        try:
            self._engine_max_len = int(value) if value else None
        except (TypeError, ValueError):
            self._engine_max_len = None

    def for_prompt(self, prompt: ChatPrompt) -> Any:
        defaults = dict(prompt.sampling)
        limits = [defaults.pop("max_tokens", None), self._explicit.get("max_tokens")]
        if self._model is not None:
            max_len = self._engine_max_len
            if max_len is None:
                max_len = _serve_max_model_len(self._model, self._max_model_len)
            limits.append(max_len - len(prompt.token_ids))
        limit = min((v for v in limits if v is not None), default=None)
        if self._seed_base is not None:  # HALO_SAMPLING_SEED: one SamplingParams per request, seeded by its prompt
            fields = {**defaults, **self._explicit}
            if limit is not None:
                fields["max_tokens"] = limit
            fields["seed"] = prompt_seed(self._seed_base, prompt.token_ids)
            return self._cls(**fields)
        key = (tuple(sorted(defaults.items())), limit)
        params = self._variants.get(key)
        if params is None:
            fields = {**defaults, **self._explicit}
            if limit is not None:
                fields["max_tokens"] = limit
            params = self._variants[key] = self._cls(**fields)
        return params


class VLLMEngine:
    """Thin wrapper around vLLM's LLM interface (single device by default)."""

    def __init__(self, model: str, *, allow_tensor_parallel: bool = False, **kwargs: Any):
        try:
            from vllm import LLM, SamplingParams
        except Exception as exc:
            raise RuntimeError(
                "vLLM is required to instantiate VLLMEngine. "
                "Install vllm and ensure GPU access."
            ) from exc

        sampling_options = kwargs.pop("sampling_params", {}) or {}
        sampling_defaults = {"temperature": 0.2, "top_p": 0.9, "max_tokens": 1024}
        sampling_defaults.update(sampling_options)
        if prefix_cache_stats_enabled():
            LOGGER.warning("HALO_PREFIX_CACHE_STATS is only recorded by the streaming engine (HALO_GPU_STREAMING=1)")

        # Each worker already constrains visibility to a single device via CUDA_VISIBLE_DEVICES,
        # so we rely on vLLM defaults and do not request tensor parallelism explicitly.
        if not allow_tensor_parallel:
            kwargs.pop("tensor_parallel_size", None)
        self._engine = LLM(model=model, **kwargs)
        self._sampling = _SamplingTable(SamplingParams, sampling_defaults, model, kwargs.get("max_model_len"))
        try:
            self._sampling.set_engine_max_model_len(self._engine.llm_engine.model_config.max_model_len)
        except Exception:  # pragma: no cover - older vLLM: fall back to building the ModelConfig on first use
            LOGGER.debug("engine max_model_len unavailable; computed on first request", exc_info=True)

    def generate(self, prompt: "ChatPrompt", *, label: str | None = None, **kwargs: Any) -> str:
        return self.generate_batch([prompt], label=label, **kwargs)[0]

    def generate_batch(
        self, prompts: Sequence["ChatPrompt"], *, label: str | None = None, **kwargs: Any
    ) -> List[str]:
        if not prompts:
            return []
        sampling_params = kwargs.get("sampling_params")
        if sampling_params is None:
            sampling_params = [self._sampling.for_prompt(p) for p in prompts]
        outputs = self._engine.generate([engine_input(p) for p in prompts], sampling_params)
        responses: List[str] = []
        for prompt, output in zip(prompts, outputs):
            responses.append(completion_text(prompt, output.outputs[0]))
        return responses


# vLLM-style engine kwargs (what Halo's ``engine_kwargs`` carry) -> SGLang ``ServerArgs`` names.
_SGLANG_ENGINE_ARG_NAMES = {
    "tensor_parallel_size": "tp_size",
    "pipeline_parallel_size": "pp_size",
    "data_parallel_size": "dp_size",
    "gpu_memory_utilization": "mem_fraction_static",
    "max_model_len": "context_length",
    "max_num_seqs": "max_running_requests",
    "tokenizer": "tokenizer_path",
    "seed": "random_seed",
    "enforce_eager": "disable_cuda_graph",
}
# vLLM-style sampling options -> SGLang sampling-param names.
_SGLANG_SAMPLING_NAMES = {
    "max_tokens": "max_new_tokens",
    "min_tokens": "min_new_tokens",
    "seed": "sampling_seed",
}
# Halo keeps one completion per prompt (VLLMEngine uses ``outputs[0]``), so never ask for more.
_SGLANG_SAMPLING_DROP = frozenset({"n", "best_of"})


def _sglang_param_names(module: str, attr: str) -> frozenset[str] | None:
    """Names accepted by SGLang's ``module.attr`` (dataclass or class); None if unknown."""
    try:
        target = getattr(importlib.import_module(module), attr)
        if dataclasses.is_dataclass(target):
            return frozenset(f.name for f in dataclasses.fields(target) if f.init)
        params = inspect.signature(target).parameters.values()
    except Exception:
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    return frozenset(p.name for p in params)


def _to_sglang_kwargs(
    options: Mapping[str, Any],
    renames: Mapping[str, str],
    accepted: frozenset[str] | None,
    *,
    what: str,
    drop: frozenset[str] = frozenset(),
) -> Dict[str, Any]:
    """Rename vLLM-style keys to SGLang's and drop the ones SGLang does not accept."""
    translated: Dict[str, Any] = {}
    dropped: List[str] = []
    for key, value in options.items():
        name = renames.get(key, key)
        if key in drop or (accepted is not None and name not in accepted):
            dropped.append(key)
            continue
        translated[name] = value
    if dropped:
        LOGGER.warning("SGLangEngine: ignoring %s not supported by SGLang: %s", what, sorted(dropped))
    return translated


def _to_sglang_sampling(options: Mapping[str, Any]) -> Dict[str, Any]:
    translated = _to_sglang_kwargs(
        options,
        _SGLANG_SAMPLING_NAMES,
        _sglang_param_names("sglang.srt.sampling.sampling_params", "SamplingParams"),
        what="sampling params",
        drop=_SGLANG_SAMPLING_DROP,
    )
    # Values whose vLLM conventions differ from SGLang's validation.
    if translated.get("top_k") == 0:  # vLLM: 0 disables top-k; SGLang uses -1
        translated["top_k"] = -1
    penalty = translated.get("repetition_penalty")
    if isinstance(penalty, (int, float)) and penalty > 2.0:
        LOGGER.warning("SGLangEngine: repetition_penalty %.2f clipped to SGLang's maximum 2.0", penalty)
        translated["repetition_penalty"] = 2.0
    return translated


def _to_sglang_engine_args(options: Mapping[str, Any]) -> Dict[str, Any]:
    options = dict(options)
    prefix_caching = options.pop("enable_prefix_caching", None)
    if prefix_caching is not None:
        # SGLang's radix (prefix) cache is on by default; only the switch is inverted.
        options["disable_radix_cache"] = not prefix_caching
    return _to_sglang_kwargs(
        options,
        _SGLANG_ENGINE_ARG_NAMES,
        _sglang_param_names("sglang.srt.server_args", "ServerArgs"),
        what="engine args",
    )


class SGLangSubprocessError(RuntimeError):
    """An SGLang scheduler/detokenizer subprocess failed (it signalled SIGQUIT)."""


def _raise_on_sigquit(signum: int, frame: Any) -> None:
    # Replaces SGLang's default handler, which SIGKILLs the whole hosting process
    # tree: raising lets the GPU worker report the failure as a node error.
    raise SGLangSubprocessError("An SGLang subprocess failed; see its log for the cause.")


def _child_processes() -> List[Any]:
    """All descendant processes of this process (psutil ships with SGLang)."""
    try:
        import psutil

        return psutil.Process().children(recursive=True)
    except Exception:
        return []


def _has_exited(proc: Any) -> bool:
    """Whether ``proc`` has fully exited (all threads gone, so its GPU memory is freed).

    A zombie *status* is not enough: the thread-group leader turns zombie while
    other threads may still hold the CUDA context. For our children,
    ``waitid(WNOWAIT)`` reports full exit without reaping them, leaving that to
    their owner (multiprocessing also collects its own resource tracker).
    """
    try:
        return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except (ChildProcessError, AttributeError):  # not our child (or no waitid)
        try:
            return not proc.is_running()
        except Exception:
            return True


def _wait_for_exit(procs: Sequence[Any], timeout: float = 30.0) -> None:
    """Block until ``procs`` have exited, i.e. their GPU memory is back."""
    deadline = time.monotonic() + timeout
    alive = [proc for proc in procs if not _has_exited(proc)]
    while alive and time.monotonic() < deadline:
        time.sleep(0.05)
        alive = [proc for proc in alive if not _has_exited(proc)]
    if alive:
        LOGGER.warning(
            "SGLang subprocesses still alive %.0fs after shutdown: %s",
            timeout,
            [proc.pid for proc in alive],
        )


def _kill_and_wait(procs: Sequence[Any]) -> None:
    """SIGKILL ``procs`` and their descendants, then wait until they have exited."""
    tree = {proc.pid: proc for proc in procs}
    for proc in procs:
        try:
            tree.update((child.pid, child) for child in proc.children(recursive=True))
        except Exception:  # already gone
            pass
    for proc in tree.values():
        try:
            proc.kill()
        except Exception:
            pass
    _wait_for_exit(list(tree.values()))


class SGLangEngine:
    """Thin wrapper around SGLang's offline ``sgl.Engine`` (single device by default).

    Mirrors :class:`VLLMEngine`: it takes the same vLLM-style kwargs, mapped to
    SGLang names (``tensor_parallel_size`` -> ``tp_size``,
    ``gpu_memory_utilization`` -> ``mem_fraction_static``, ``max_tokens`` ->
    ``max_new_tokens``, ...); options SGLang does not accept are dropped.
    """

    def __init__(self, model: str, *, allow_tensor_parallel: bool = False, **kwargs: Any):
        try:
            import sglang as sgl
        except Exception as exc:
            raise RuntimeError(
                "SGLang is required to instantiate SGLangEngine. "
                "Install `sglang[all]` (see README) and ensure GPU access."
            ) from exc

        sampling_options = kwargs.pop("sampling_params", {}) or {}
        sampling_defaults = {"temperature": 0.2, "top_p": 0.9, "max_new_tokens": 1024}
        sampling_defaults.update(_to_sglang_sampling(sampling_options))

        # Same device policy as VLLMEngine: one visible GPU per worker, no TP unless allowed.
        if not allow_tensor_parallel:
            kwargs.pop("tensor_parallel_size", None)
            kwargs.pop("tp_size", None)
        engine_args = _to_sglang_engine_args(kwargs)
        # Like vLLM, cap max_new_tokens at the context length instead of failing the request.
        engine_args.setdefault("allow_auto_truncate", True)
        engine_args.setdefault("custom_sigquit_handler", _raise_on_sigquit)
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                "SGLangEngine must be created on the main thread (SGLang installs a signal handler)."
            )

        known_pids = {proc.pid for proc in _child_processes()}
        self._engine = None
        try:
            self._engine = sgl.Engine(model_path=model, **engine_args)
        except ImportError as exc:  # e.g. a frontend-only `sglang` without its runtime deps
            raise RuntimeError(
                "SGLang failed to import its runtime; install `sglang[all]` (see README)."
            ) from exc
        finally:
            # Scheduler/detokenizer subprocesses of this engine (also on a failed start).
            self._procs: List[Any] = [proc for proc in _child_processes() if proc.pid not in known_pids]
            if self._engine is None:
                _kill_and_wait(self._procs)
        self._default_sampling = sampling_defaults

    def generate(self, prompt: "ChatPrompt", *, label: str | None = None, **kwargs: Any) -> str:
        return self.generate_batch([prompt], label=label, **kwargs)[0]

    def generate_batch(
        self, prompts: Sequence["ChatPrompt"], *, label: str | None = None, **kwargs: Any
    ) -> List[str]:
        """Generate one completion per prompt.

        A per-call ``sampling_params`` dict (vLLM or SGLang names) is merged over the defaults.
        """
        if not prompts:
            return []
        if self._engine is None:
            raise RuntimeError("SGLangEngine has been shut down.")
        sampling_params = self._default_sampling
        if kwargs.get("sampling_params"):
            sampling_params = {**sampling_params, **_to_sglang_sampling(kwargs["sampling_params"])}
        # One dict per prompt: SGLang may edit a request's params in place (e.g.
        # auto-truncating max_new_tokens), so they must not be shared.
        outputs = self._engine.generate(
            prompt=list(prompts), sampling_params=[dict(sampling_params) for _ in prompts]
        )
        return [(output.get("text") or "").strip() for output in outputs]

    def shutdown(self) -> None:
        """Stop this engine's subprocesses and wait for them to exit, releasing their GPU memory.

        SGLang's own ``Engine.shutdown`` kills every child of the hosting process,
        which would also hit unrelated processes when the engine lives in the
        user's main process (Serial / Opwise processors); kill only our own tree.
        """
        engine, self._engine = self._engine, None
        if engine is None:
            return
        procs, self._procs = self._procs, []
        atexit.unregister(engine.shutdown)  # registered by sgl.Engine; would pin the engine
        _kill_and_wait(procs)


def _llm_style_engine_args(model: str, kwargs: Dict[str, Any]) -> Any:
    """``AsyncEngineArgs`` equivalent to what ``vllm.LLM(model=model, **kwargs)`` builds.

    Mirrors ``LLM.__init__``: stats logging is off unless requested, and
    ``hf_overrides`` / ``compilation_config`` / ``structured_outputs_config`` /
    ``kv_transfer_config`` / ``worker_cls`` get the same normalisation.
    """
    import cloudpickle
    from vllm.config import CompilationConfig, StructuredOutputsConfig, is_init_field
    from vllm.engine.arg_utils import AsyncEngineArgs

    kwargs = dict(kwargs)
    kwargs.setdefault("disable_log_stats", True)
    if isinstance(kwargs.get("worker_cls"), type):
        kwargs["worker_cls"] = cloudpickle.dumps(kwargs["worker_cls"])
    if isinstance(kwargs.get("kv_transfer_config"), dict):
        from vllm.config.kv_transfer import KVTransferConfig

        kwargs["kv_transfer_config"] = KVTransferConfig(**kwargs["kv_transfer_config"])
    if kwargs.get("hf_overrides") is None:
        kwargs["hf_overrides"] = {}

    compilation = kwargs.pop("compilation_config", None)
    if compilation is None:
        compilation = CompilationConfig()
    elif isinstance(compilation, int):
        compilation = CompilationConfig(level=compilation)
    elif isinstance(compilation, dict):
        compilation = CompilationConfig(**{k: v for k, v in compilation.items() if is_init_field(CompilationConfig, k)})
    structured = kwargs.pop("structured_outputs_config", None)
    if structured is None:
        structured = StructuredOutputsConfig()
    elif isinstance(structured, dict):
        structured = StructuredOutputsConfig(
            **{k: v for k, v in structured.items() if is_init_field(StructuredOutputsConfig, k)}
        )
    return AsyncEngineArgs(
        model=model,
        compilation_config=compilation,
        structured_outputs_config=structured,
        **kwargs,
    )


def prefix_cache_stats_enabled() -> bool:
    """Experiment switch ``HALO_PREFIX_CACHE_STATS=1`` (default off): the streaming vLLM engine sums the
    prefix-cache counters of its scheduler and writes them to the lifespan log (event ``prefix_cache_stats``)."""
    return os.environ.get("HALO_PREFIX_CACHE_STATS", "").strip().lower() in ("1", "true", "on", "yes")


class _PrefixCacheCounter:
    """Sums vLLM's per-step prefix-cache stats (``SchedulerStats.prefix_cache_stats``: requests, queries = tokens looked
    up, hits = tokens served from the cache) of one engine. It is a custom vLLM stat logger (duck-typed:
    ``StatLoggerManager`` only calls ``record`` / ``log`` / ``log_engine_initialized``), built per engine by
    :meth:`factory`; the default stat loggers stay off. The cumulative counters go to the lifespan log every
    ``interval_s`` seconds and once more, final, when the engine shuts down."""

    def __init__(self, model: str, interval_s: float = 30.0) -> None:
        self.model = model
        self.interval_s = interval_s
        self.requests = self.queries = self.hits = self.steps = self.resets = 0
        self.prompt_tokens = self.generation_tokens = 0  # iteration stats: tokens prefilled / generated
        self._last_emit = time.monotonic()
        self._lock = threading.Lock()

    def factory(self, vllm_config: Any, engine_index: int = 0) -> "_PrefixCacheCounter":
        return self

    def record(self, scheduler_stats: Any, iteration_stats: Any = None, engine_idx: int = 0) -> None:
        if iteration_stats is not None:
            with self._lock:
                self.prompt_tokens += int(getattr(iteration_stats, "num_prompt_tokens", 0) or 0)
                self.generation_tokens += int(getattr(iteration_stats, "num_generation_tokens", 0) or 0)
        stats = getattr(scheduler_stats, "prefix_cache_stats", None) if scheduler_stats is not None else None
        if stats is None:
            return
        with self._lock:
            self.steps += 1
            self.requests += int(stats.requests)
            self.queries += int(stats.queries)
            self.hits += int(stats.hits)
            self.resets += 1 if getattr(stats, "reset", False) else 0
        if time.monotonic() - self._last_emit >= self.interval_s:
            self.emit(final=False)

    def log(self) -> None:
        pass

    def log_engine_initialized(self) -> None:
        pass

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            q = self.queries
            return dict(requests=self.requests, queries=q, hits=self.hits, steps=self.steps, resets=self.resets,
                        hit_rate=(self.hits / q) if q else None,
                        prompt_tokens=self.prompt_tokens, generation_tokens=self.generation_tokens)

    def emit(self, *, final: bool) -> None:
        self._last_emit = time.monotonic()
        lifespan.mark("prefix_cache_stats", model=self.model, engine="vllm", final=final, **self.snapshot())


class VLLMStreamingEngine:
    """vLLM engine with per-request completion, built on the in-process ``AsyncLLM``.

    Same constructor arguments, defaults and sampling parameters as
    :class:`VLLMEngine`, but requests are admitted at any time (continuous
    batching across callers) and each one reports back as soon as it finishes:

    * ``submit(keys, prompts, on_done)`` is non-blocking; ``on_done(key, text, error)``
      is called from the engine thread, once per request, with the stripped text
      or the exception.
    * ``abort(keys)`` / ``abort_all()`` cancel requests (no callback for them).
    * ``generate`` / ``generate_batch`` keep the blocking API on top of ``submit``.

    ``AsyncLLM`` lives on a private event-loop thread. ``shutdown`` stops the engine
    core and waits until its process has exited, i.e. the GPU memory is released.
    """

    supports_streaming = True

    def __init__(self, model: str, *, allow_tensor_parallel: bool = False, **kwargs: Any):
        try:
            from vllm import SamplingParams
            from vllm.usage.usage_lib import UsageContext
            from vllm.v1.engine.async_llm import AsyncLLM
        except Exception as exc:
            raise RuntimeError(
                "vLLM is required to instantiate VLLMStreamingEngine. "
                "Install vllm and ensure GPU access."
            ) from exc

        sampling_options = kwargs.pop("sampling_params", {}) or {}
        sampling_defaults = {"temperature": 0.2, "top_p": 0.9, "max_tokens": 1024}
        sampling_defaults.update(sampling_options)
        if not allow_tensor_parallel:
            kwargs.pop("tensor_parallel_size", None)
        self._sampling = _SamplingTable(SamplingParams, sampling_defaults, model, kwargs.get("max_model_len"))

        import asyncio

        self._asyncio = asyncio
        self._tasks: Dict[Any, Any] = {}  # key -> asyncio.Task (loop thread only)
        self._ids = itertools.count()
        self._id_prefix = f"halo-{os.getpid()}-{id(self):x}"
        self._closed = False
        self._llm: Any = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="halo-vllm-async", daemon=True)

        engine_args = _llm_style_engine_args(model, kwargs)
        known_pids = {proc.pid for proc in _child_processes()}
        self._thread.start()

        self._prefix_counter: _PrefixCacheCounter | None = None
        from_engine_kwargs: Dict[str, Any] = {}
        if prefix_cache_stats_enabled():
            self._prefix_counter = _PrefixCacheCounter(model)
            from_engine_kwargs["stat_loggers"] = [self._prefix_counter.factory]

        async def create() -> Any:
            return AsyncLLM.from_engine_args(engine_args, usage_context=UsageContext.LLM_CLASS, **from_engine_kwargs)

        try:
            self._llm = asyncio.run_coroutine_threadsafe(create(), self._loop).result()
            try:
                self._sampling.set_engine_max_model_len(self._llm.model_config.max_model_len)
            except Exception:  # pragma: no cover - fall back to building the ModelConfig on first use
                LOGGER.debug("engine max_model_len unavailable; computed on first request", exc_info=True)
        except BaseException:
            self._stop_loop()
            _kill_and_wait([p for p in _child_processes() if p.pid not in known_pids])
            raise
        self._procs: List[Any] = [proc for proc in _child_processes() if proc.pid not in known_pids]

    # ---- event-loop plumbing -------------------------------------------------

    def _run_loop(self) -> None:
        self._asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _stop_loop(self) -> None:
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10.0)
        if not self._thread.is_alive():
            self._loop.close()

    def _request_params(self, sampling_params: Any = None, prompt: Any = None) -> Any:
        """Per-request copy of the sampling parameters, final output only (no per-token streaming)."""
        from vllm.sampling_params import RequestOutputKind

        params = (sampling_params or self._sampling.for_prompt(prompt)).clone()
        params.output_kind = RequestOutputKind.FINAL_ONLY
        return params

    async def _run_request(self, key: Any, prompt: "ChatPrompt", params: Any, on_done: Callable[..., None]) -> None:
        request_id = f"{self._id_prefix}-{next(self._ids)}"
        text: str | None = None
        error: BaseException | None = None
        try:
            final = None
            async for output in self._llm.generate(engine_input(prompt), params, request_id):
                final = output
            if final is None:
                raise RuntimeError(f"vLLM returned no output for request {request_id}")
            text = completion_text(prompt, final.outputs[0])
        except self._asyncio.CancelledError:
            raise  # aborted by the caller: no callback
        except BaseException as exc:  # request failure or dead engine
            error = exc
        finally:
            self._tasks.pop(key, None)
        on_done(key, text, error)

    # ---- streaming API -------------------------------------------------------

    def submit(
        self,
        keys: Sequence[Any],
        prompts: Sequence["ChatPrompt"],
        on_done: Callable[[Any, str | None, BaseException | None], None],
        *,
        label: str | None = None,
        sampling_params: Any = None,
    ) -> None:
        """Admit one request per (key, prompt); ``keys`` must be unique among live requests."""
        if self._closed:
            raise RuntimeError("VLLMStreamingEngine has been shut down.")
        if len(keys) != len(prompts):
            raise ValueError("keys and prompts must have the same length")
        items = [(key, prompt, self._request_params(sampling_params, prompt)) for key, prompt in zip(keys, prompts)]

        def start() -> None:
            for key, prompt, params in items:
                self._tasks[key] = self._loop.create_task(self._run_request(key, prompt, params, on_done))

        self._loop.call_soon_threadsafe(start)

    def abort(self, keys: Sequence[Any]) -> None:
        keys = list(keys)

        def cancel() -> None:
            for key in keys:
                task = self._tasks.get(key)
                if task is not None:
                    task.cancel()

        if not self._closed and self._loop.is_running():
            self._loop.call_soon_threadsafe(cancel)

    def abort_all(self) -> None:
        def cancel() -> None:
            for task in list(self._tasks.values()):
                task.cancel()

        if not self._closed and self._loop.is_running():
            self._loop.call_soon_threadsafe(cancel)

    def is_healthy(self) -> bool:
        """False once the event-loop thread or the engine core is gone."""
        if self._closed or not self._thread.is_alive():
            return False
        try:
            return not self._llm.errored
        except Exception:
            return False

    # ---- blocking API (same contract as VLLMEngine) ---------------------------

    def generate(self, prompt: "ChatPrompt", *, label: str | None = None, **kwargs: Any) -> str:
        return self.generate_batch([prompt], label=label, **kwargs)[0]

    def generate_batch(
        self, prompts: Sequence["ChatPrompt"], *, label: str | None = None, **kwargs: Any
    ) -> List[str]:
        if not prompts:
            return []
        done: "queue.Queue[tuple[Any, str | None, BaseException | None]]" = queue.Queue()
        base = next(self._ids)
        keys = [("blocking", base, pos) for pos in range(len(prompts))]
        self.submit(
            keys,
            prompts,
            lambda key, text, err: done.put((key, text, err)),
            label=label,
            sampling_params=kwargs.get("sampling_params"),
        )
        responses: List[str] = [""] * len(prompts)
        for _ in prompts:
            key, text, err = done.get()
            if err is not None:
                self.abort(keys)
                raise err
            responses[key[2]] = text or ""
        return responses

    def shutdown(self) -> None:
        """Abort in-flight requests, stop the engine core and wait until its process has exited."""
        if self._closed:
            return
        self._closed = True

        async def close() -> None:
            tasks = list(self._tasks.values())
            for task in tasks:
                task.cancel()
            if tasks:
                await self._asyncio.wait(tasks, timeout=5.0)
            if self._llm is not None:
                self._llm.shutdown()

        failed = False
        try:
            if self._loop.is_running():
                self._asyncio.run_coroutine_threadsafe(close(), self._loop).result(timeout=60.0)
        except BaseException as exc:  # includes the timeout of a hung AsyncLLM.shutdown()
            failed = True
            LOGGER.warning("Error while shutting down AsyncLLM; killing the engine core", exc_info=True)
            if not isinstance(exc, Exception):
                self._finish_shutdown(failed)
                raise
        self._finish_shutdown(failed)

    def _finish_shutdown(self, failed: bool) -> None:
        counter = getattr(self, "_prefix_counter", None)
        if counter is not None:
            counter.emit(final=True)
        procs, self._procs = self._procs, []
        if failed:
            # A graceful shutdown that did not complete can leave the engine core (and its
            # workers) alive with the GPU memory: kill the tree and wait, as SGLangEngine does.
            _kill_and_wait(procs)
        self._stop_loop()
        self._llm = None
        _wait_for_exit(procs)
        stragglers = [proc for proc in procs if not _has_exited(proc)]
        if stragglers:
            _kill_and_wait(stragglers)


# node.engine -> (engine class name, label); classes are looked up at build time.
_LLM_ENGINES = {"vllm": ("VLLMEngine", "VLLM"), "sglang": ("SGLangEngine", "SGLang")}


def _engine_factory(
    engine: str,
    allow_tensor_parallel: bool,
    engine_kwargs: Dict[str, Any],
    streaming: bool = False,
) -> Callable[[Node], LLMEngine]:
    """Factory building the engine class for nodes with ``node.engine == engine``.

    With ``streaming``, vLLM nodes get a :class:`VLLMStreamingEngine`; SGLang is unaffected.
    """
    cls_name, label = _LLM_ENGINES[engine]
    if streaming and engine == "vllm":
        cls_name = "VLLMStreamingEngine"

    def factory(node: Node) -> LLMEngine:
        if node.engine != engine:
            raise ValueError(f"Cannot build {label} engine for node '{node.id}' with engine {node.engine}")
        if not node.model:
            raise ValueError(f"Node '{node.id}' is missing a model name.")
        kwargs = engine_kwargs
        if engine == "vllm" and _lineage.engine_overrides_active():
            # the prefix-reuse experiment's switches HALO_KV_CACHE_TOKENS / HALO_PREFIX_CACHING=0 (off by default: ``engine_kwargs`` is used as is)
            kwargs = _lineage.engine_kwargs_with_overrides(
                engine_kwargs, lambda override: _serve_max_model_len(node.model, override), model=node.model)
        built = globals()[cls_name](model=node.model, allow_tensor_parallel=allow_tensor_parallel, **kwargs)
        if kwargs is not engine_kwargs:
            lifespan.mark(
                "kv_cache_config", model=node.model, cap_tokens=_lineage.kv_cache_cap_tokens(),
                blocks=kwargs.get("num_gpu_blocks_override"), max_model_len=kwargs.get("max_model_len"),
                prefix_caching=kwargs.get("enable_prefix_caching", True),
                kv_groups=_lineage.kv_cache_groups(node.model), effective_kv_tokens=_lineage.effective_kv_tokens(built, node.model))
        return built

    return factory


def make_llm_provider(
    *, allow_tensor_parallel: bool = False, streaming: bool = False, **engine_kwargs: Any
) -> EngineProvider:
    """Provider that builds a VLLMEngine or SGLangEngine per ``node.engine`` (per worker-process).

    ``engine_kwargs`` use vLLM names; SGLangEngine maps them to SGLang's. With
    ``streaming`` (not forwarded to the engines), vLLM nodes get a
    :class:`VLLMStreamingEngine` instead of the blocking :class:`VLLMEngine`.
    """
    factories = {
        name: _engine_factory(name, allow_tensor_parallel, engine_kwargs, streaming) for name in _LLM_ENGINES
    }

    def factory(node: Node) -> LLMEngine:
        build = factories.get(node.engine)
        if build is None:
            raise ValueError(
                f"Cannot build LLM engine for node '{node.id}' with engine {node.engine}"
            )
        return build(node)

    return EngineProvider(factory=factory)
