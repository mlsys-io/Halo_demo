<div style="text-align: center;">
    <img src="figs/logo.jpg" alt="Halo logo" width="400" height="150">
    <br>
    <a href="https://arxiv.org/abs/2509.02121" target="_blank">
    <img src="https://img.shields.io/badge/arXiv-2509.02121-b31b1b.svg" 
        alt="arXiv" width="100" style="vertical-align:middle;">
    </a>
</div>


# Halo: Batch Query Processing and Optimization for Agentic Workflows
Here is the prototype for Halo, a novel system that unifies LLM serving with query optimization
to efficiently process batch agentic workflows.

<div style="text-align: center;">
    <img src="figs/overview.png" alt="Halo overview" width="640">
</div>

We identify key features in our design:

- **Unified Framework**: Halo integrates LLM serving and query optimization into a single framework, simplifying deployment and management.
- **Batch Processing**: The system is optimized for batch processing, allowing for efficient handling of large volumes of queries leveraging techniques like cache reuse and prefix caching.
- **Query Optimization**: Halo employs advanced techniques to optimize query execution, targeting reduced latency and redundant context exchange while adapting to varying workloads and resource availability.

We hope Halo can be deployed in broader scenarios and achieve larger cost savings in the era of large generative models.
## Installation
1. Install [uv](https://astral.sh/uv/) for environment management:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

2. Build Halo's environment:
```bash
uv venv
uv sync
source .venv/bin/activate
```

Pure-LLM workflows need nothing more. Workflows that attach SQL `db_queries`
to a node additionally require a Postgres backend — install that extra with
`uv sync --extra postgres`.

Nodes with `engine: sglang` run on [SGLang](https://github.com/sgl-project/sglang)
instead of vLLM. Current SGLang and vLLM releases pin different PyTorch builds,
so install the SGLang runtime in its own environment; Halo imports each engine
lazily, so there `uv pip install "sglang[all]>=0.5.9" pyyaml pulp && uv pip install --no-deps -e .`
is enough to run SGLang-only templates.

> The DP scheduler has an optional Rust core (`halo/optimizers/dp_core_rs`). Until
> it is built and selected, the DP solver runs its Python implementation; see
> [Optional Rust core of the DP solver](#optional-rust-core-of-the-dp-solver).

## Usage
1. Describe your workflow as a declarative graph (`templates/example_chain.yaml`).
A graph has typed `nodes` (an `input` node plus `inference` nodes with
`engine: vllm`) and `edges` that map one node's outputs into the next node's
inputs:
```yaml
graph:
  name: example_two_stage_cot
  nodes:
    - id: user_input
      type: input
      outputs: [user_query]
    - id: reason
      type: inference
      engine: vllm
      model: meta-llama/Llama-3.2-3B-Instruct
      system_prompt: "Answer with multi-step chain-of-thought reasoning."
      inputs: [user_query]
      outputs: [reasoning]
    - id: answer
      type: inference
      engine: vllm
      model: meta-llama/Llama-3.1-8B-Instruct
      system_prompt: "Using the prior reasoning, give a concise final answer."
      inputs: [user_query, reasoning]
      outputs: [final_answer]
  edges:
    - {from: user_input, to: reason,  mapping: {user_query: "{{ user_query }}"}}
    - {from: reason,     to: answer,  mapping: {user_query: "{{ user_query }}", reasoning: "{{ reasoning }}"}}
```
A node may use `engine: sglang` instead, with the same fields, and a template
may mix both engines: SGLang nodes are costed, planned, and batched like vLLM
nodes, and each GPU worker hosts whichever engine its current node needs.
`engine_kwargs` passed to a processor use vLLM names (e.g.
`gpu_memory_utilization`, `sampling_params={"max_tokens": ...}`); Halo maps
them to SGLang's equivalents and drops options SGLang does not accept.
SGLang starts its scheduler with `spawn`, so run such workflows from a script
guarded by `if __name__ == "__main__":`.

A node may also carry `db_queries` (SQL with `:named` parameters); Halo splits
those into standalone CPU nodes and schedules them alongside the LLM nodes.
Identical SQL statements across the queries of a batch execute once and share
their result. Only read-only statements without volatile functions are shared;
writes run once per query and invalidate cached reads, and a query marked
`coalesce: false` (e.g. one calling a volatile user-defined function) is never
shared. HTTP (`engine: http`) and local-function (`type: processor`)
nodes are coalesced the same way when the template declares them deterministic
with `coalesce: true`; calls are then keyed by the node's bound inputs and
rendered request fields. When a template mixes SQL and HTTP operators, the
planner places them on separate CPU workers so a slow API call cannot block
database work. API and local-function calls can also be embedded in an LLM
node as `tool_calls` (each with a `name`, `kind: http|processor`, and the tool's
fields; `post_llm: true` runs it after the LLM on the LLM's outputs, and an
optional `inputs` list overrides the defaults); the parser extracts them into
standalone tool nodes, just like `db_queries`.

An HTTP node that declares a `url` (with optional `method`, `params`, `headers`,
`json`/`body`, `timeout_s`, and a `response_path` such as
`choices.0.message.content`) issues that request live, so an API-served LLM runs
as an opaque HTTP operator whose profiled latency enters the plan. Adding
`latency_s` (or `latency_ms`) keeps the request but pads each call to a
Gamma-distributed latency with that mean, sleeping only for the remainder. An HTTP
node that declares `sleep_s` (or `sleep_ms`) is served by latency injection alone,
as in the paper's experiments, and never contacts its `url`. A graph-level `loops` entry
(e.g. `{nodes: [writer, critic], max_iterations: 3}`) unrolls a bounded loop into
a static DAG; edges that point backwards in the listed order link each iteration
to the next, and every operator of an iteration waits for the whole previous
iteration of the same query. An `exit_when` entry (`{node, output, equals | regex}`)
lets a query leave the loop after the iteration in which the condition holds: its
remaining iterations are skipped and the loop's outputs pass through to the
operators after the loop. `expected_continue: [p1, p2, ...]` tells the planner which
fraction of the queries is expected to continue after iteration k, so later
iterations are costed with that many active queries (`HALO_LOOP_PLAN=n` costs every
iteration with the whole batch). `templates/exps/e3_finewiki_factcheck_loop.yaml`
is a complete example.

Every LLM operator is sent as the standard two-message chat request: the system
prompt, and a user message with one `[Input::name]` block per input and one
`[DB::query]` block per SQL result of the operator's own `db_queries`. Halo renders
it with the model's chat template exactly as vLLM's OpenAI-compatible server
(`vllm serve`) renders a `/v1/chat/completions` request (Qwen3: the Hugging Face
template; gpt-oss: the harmony format), applies the same sampling defaults
(temperature 0.2, top_p 0.9, max_tokens 1024; fields the request does not set come
from the model's `generation_config`), and parses the reply as the endpoint's
`message.content` (gpt-oss: the final channel). A workflow therefore sees the same
prompts under Halo as under a framework that calls `vllm serve`.

2. Parse the graph, build an optimized execution plan, and run a batch:
```python
from halo import GraphTemplateParser, GraphOptimizer, MultiProcessGraphProcessor

# 1) Parse the declarative workflow into a typed graph
graph = GraphTemplateParser("templates/example_chain.yaml").parse()

# 2) Optimize: a single-pass DP picks node order, worker placement, and query
#    order, tracking model/cache reuse. scheduler_mode also accepts
#    "rr_topo", "random_topo", "greedy", "milp", or "auto" (the same as "dp").
optimizer = GraphOptimizer(num_gpus=2, scheduler_mode="dp", plan_mode="default")
plan = optimizer.build_plan(graph, sample_contexts=[{"user_query": "What is a machine learning system?"}])

# 3) Execute the plan over a batch of queries (one context dict per query)
queries = ["What is a machine learning system?", "Explain prefix caching."]
processor = MultiProcessGraphProcessor(persistent_workers=True, max_batch_size=256)
results = processor.run_batch(plan, graph, [{"user_query": q} for q in queries])
processor.close()

for q, ctx in zip(queries, results):
    print(q, "->", ctx.get("final_answer"))
```
`max_batch_size` is the micro-batch: how many instances of an operator the
Processor dispatches at a time (default 32; the paper's runs use 256).
`max_tool_inflight=k` applies backpressure: at most `k` query instances are in
flight per CPU (tool) worker, and further ready tool tasks wait in the scheduler
until the backend drains (off by default).

The paper's runs also switch on four runtime mechanisms of the Processor through
environment variables (all off by default):

| Variable | Effect |
|---|---|
| `HALO_GPU_STREAMING=1` | GPU workers run a streaming vLLM engine: requests enter the engine as they become ready and results return per instance |
| `HALO_TAIL_STEAL=1` | when an operator's last instances are queued on a busy GPU, an idle GPU takes some of them if the estimated gain covers a model load |
| `HALO_STEAL_BLOCKED=1` | a GPU whose next planned operator still waits on upstream work may steal as well |
| `HALO_GPU_AUTO=1` | with streaming, each engine holds at most one micro-batch of instances and is refilled in plan order |

The cost model's constants can be overridden the same way: the model-load time is
`HALO_COST_MODEL_INIT_FIXED_SEC + HALO_COST_MODEL_INIT_SEC_PER_B * |m|` (defaults
15.8 s and 0.70 s per billion parameters, measured on H200 GPUs; a first load on an
empty GPU costs `HALO_COST_MODEL_INIT_FIRST_FACTOR` = 0.5 of that), and `HALO_RHO`
(0.9) discounts an LLM operator that runs right after its parent on the worker that
holds its model. The planner estimates an LLM operator's inference time as
`(a * |m| + b * N) * kappa`, with `a` = 0.5 s per billion parameters and `b` = 0.11 s per
query fitted on H200 GPUs, and `kappa` >= 1 the slowdown once the engine's KV cache
cannot hold the micro-batch (1 otherwise; `halo/costmodel.py`). SQL `EXPLAIN` costs are
converted to seconds with one scale factor per database (`SQL_SCALE_BY_DB` in
`halo/optimizer.py`). These constants are calibrated per machine. `scripts/batch_inference.py` runs a template end to end with these
settings (`--max-batch-size 256 --db-concurrency 64` by default).

`build_plan` (planning) runs on CPU; `run_batch` (execution) needs the GPUs and
model weights for the `vllm`/`sglang` nodes. With `plan_mode="profiled"` and `db_queries`
present, planning also profiles SQL via `EXPLAIN`, which requires Postgres.
Before planning, HTTP and local-function nodes are invoked on the sample
contexts and timed; the DP planner uses the mean latency as their cost.

## Evaluation workloads
`templates/exps/` holds the paper's six evaluation templates (W1–W6) over IMDb,
FineWiki, and TPC-H, and the refinement loop with early exit (E3) over FineWiki. Their HTTP operators call a local mock API,
`scripts/mock_api.py`, which answers from the same Postgres databases; see
[`templates/exps/README.md`](templates/exps/README.md) for the data setup, the
operators, and how to run a template.

## Optional Rust core of the DP solver
The epoch-DP scheduler (`scheduler_mode="dp"`) has an optional Rust implementation of its
search in `halo/optimizers/dp_core_rs` ([PyO3](https://pyo3.rs), built with
[maturin](https://www.maturin.rs)). It only makes planning faster: if the extension is not
built or not selected, the solver runs the Python implementation in `halo/optimizers/dp.py`.

**Prerequisites.** Python >= 3.12, a stable Rust toolchain ([rustup](https://rustup.rs);
tested with rustc 1.100 on macOS arm64), a C linker (Xcode command-line tools on macOS,
`gcc` or `clang` on Linux), and `maturin>=1.7`. The first build downloads the crates pinned
in `Cargo.lock`.

**Build**, in the virtual environment of the Installation section:
```bash
uv pip install "maturin>=1.7,<2.0"
(cd halo/optimizers/dp_core_rs && maturin develop --release --uv)
python -c "import halo.optimizers.dp as d; print(d._HAS_DP_RUST)"   # True once the extension loads
```
This installs the compiled module as `halo/optimizers/_dp_core_rs*.so` (git-ignored). Drop
`--uv` in a virtual environment that has `pip`. Build with maturin, not plain `cargo build`:
the extension leaves the Python symbols to the interpreter, so `cargo build` alone fails to
link on macOS (`cargo check` works).

**Use.** Set `HALO_DP_USE_RUST=1` in the environment of the process that calls `build_plan`.
The solver then calls the Rust core, except with `HALO_DP_CPU_COST_MODE=naive` and for
early-exit loops that are costed with their expected activity (the default for a loop with an
`expected_continue` prior; `HALO_LOOP_PLAN=n` costs every round with the whole batch). In
those cases, and if the call fails, it silently runs the Python implementation, so check
`_HAS_DP_RUST` as above or run the parity script below.

**Same plans?** The Rust core searches the same space with the same cost model and returns a
plan of the same best cost as the Python solver. The DP often has several equally good plans,
for example when GPU workers or operators are interchangeable, and the two implementations
break such ties differently. A plan can therefore put an operator on another one of two
interchangeable workers, and in the synthetic graphs of the parity script interchangeable
operators swap epochs. The script reports, per case, how the two plans differ.

**Parity check.**
```bash
python scripts/bench_dp_rust_parity.py            # synthetic graphs + templates/exps; M = 3, 8 GPUs; N = 256, 1024
python scripts/bench_dp_rust_parity.py --strict   # also require identical (worker, node) sets in every epoch
```
Each case is planned with both solvers (the templates without a database or network:
`plan_mode="baseline"`, HTTP operators costed with their declared latency). The script
verifies that the Rust core actually ran, compares the best cost, the schedule, and the
selected SQL plans, and prints the planning time of both solvers; `--json PATH` saves the
table. The early-exit loop template is planned with `HALO_LOOP_PLAN=expected` (Python only,
reported as `n/a`) and with `HALO_LOOP_PLAN=n`. See the script's docstring for the schedule
classes and the exit status.

## Citation
If you find this project useful, please consider citing our work:
```bib
@misc{shen2025batchqueryprocessingoptimization,
      title={Batch Query Processing and Optimization for Agentic Workflows}, 
      author={Junyi Shen and Noppanat Wadlom and Yao Lu},
      year={2025},
      eprint={2509.02121},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2509.02121}, 
}
```