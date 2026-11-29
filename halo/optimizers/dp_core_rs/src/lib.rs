//! Rust DP solver for Halo's GraphOptimizer.
//!
//! This mirrors the Python `DPSolver._solve` in `halo/optimizers/dp.py`.
//! Inputs are produced by `DPSolver._build_rust_input`. The two sides must agree
//! on the keys of the payload dict; mismatches surface as a `PyRuntimeError`
//! and the Python solver falls back to its own implementation.
//!
//! Payload schema:
//! - Python source of truth: `halo/optimizers/dp_payload.py::RustPayload`.
//! - Adding a new knob requires (1) field on `RustPayload`, (2) field on
//!   `DPSolverConfig` in `halo/optimizers/dp_config.py`, (3) extract in
//!   `parse_input` below. Drift between any of the three is a silent fallback
//!   to the Python solver.
//!
//! Cost model per epoch (must stay in sync with Python):
//!
//!     epoch_cost = epoch_penalty
//!                + max_w * gpu_cost_max
//!                + sum_w * gpu_cost_sum
//!                + cpu_load_weight(epoch) * cpu_load_cost
//!                + depth_penalty
//!
//! where ``cpu_load_weight(epoch) = cpu_load_cost_weight * (1 + cpu_load_early_weight / (1 + epoch))``
//! when neither ``disable_cpu_load_cost`` nor the ``cpu_cost_mode == "naive"``
//! short-circuit applies. The ``disable_epoch_batch_cost`` flag zeroes
//! ``epoch_penalty`` and ``depth_penalty``.

use hashbrown::{HashMap, HashSet};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyList, PyTuple};
use pyo3::Bound;

// =========================================================================
// Input parsing helpers
// =========================================================================

fn dict_required<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    match dict.get_item(key)? {
        Some(v) => Ok(v),
        None => Err(PyRuntimeError::new_err(format!(
            "Rust DP input missing required key '{}'",
            key
        ))),
    }
}

fn dict_required_or<'py>(
    dict: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Bound<'py, PyAny>> {
    for key in keys {
        if let Some(v) = dict.get_item(key)? {
            return Ok(v);
        }
    }
    Err(PyRuntimeError::new_err(format!(
        "Rust DP input missing required key (any of {:?})",
        keys
    )))
}

fn dict_optional_f64(dict: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match dict.get_item(key)? {
        Some(v) => Ok(v.extract::<f64>()?),
        None => Ok(default),
    }
}

fn dict_optional_bool(dict: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match dict.get_item(key)? {
        Some(v) => Ok(v.extract::<bool>()?),
        None => Ok(default),
    }
}

fn dict_optional_str(
    dict: &Bound<'_, PyDict>,
    key: &str,
    default: &str,
) -> PyResult<String> {
    match dict.get_item(key)? {
        Some(v) => Ok(v.extract::<String>()?),
        None => Ok(default.to_string()),
    }
}

// =========================================================================
// Domain types
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerKind {
    Gpu,
    Cpu,
}

#[derive(Clone, Debug)]
struct WorkerSpec {
    id: String,
    kind: WorkerKind,
}

#[derive(Debug)]
struct PlanChoice {
    /// vLLM-side base cost (raw_cost * scale, with floor). Cache multiplier
    /// is applied per-window via ``cache_multiplier_fn``.
    base_cost: f64,
    sig_id: i32,
    choice_obj: Py<PyAny>,
}

#[derive(Debug)]
struct QuerySpec {
    name: String,
    plans: Vec<PlanChoice>,
}

#[derive(Debug)]
struct NodeSpec {
    id: String,
    is_gpu: bool,
    model_id: i32,
    queries: Vec<QuerySpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
struct WorkerCanonSig {
    /// 1 = gpu, 0 = cpu. Mirrors Python's `_worker_signature` (sans
    /// capacity, which is constant within a kind in the current pool).
    kind: u8,
    last_model: i32,
    last_node: i32,
}

#[derive(Clone, Debug)]
struct WorkerState {
    last_model: i32,
    last_node: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SolverKey {
    done_mask: u64,
    epoch_idx: u32,
    /// Canonical (sorted-by-signature) worker state, as in the canonical
    /// memo key of the Python solver.
    /// Two callers reaching the same multiset of (kind, last_model,
    /// last_node) signatures hit the same memo entry; the perm to map
    /// canonical positions back to original worker indices is recomputed
    /// per call and not part of the key.
    workers: Vec<WorkerCanonSig>,
}

#[derive(Debug)]
struct Memoized {
    cost: f64,
    schedule: Vec<(usize, usize, usize)>, // (epoch, worker_idx, node_idx)
    plans: HashMap<(usize, String), Py<PyAny>>,
}

struct RustInput {
    nodes: Vec<NodeSpec>,
    workers: Vec<WorkerSpec>,
    gpu_workers: Vec<usize>,
    cpu_workers: Vec<usize>,
    node_worker_options: Vec<Vec<usize>>,
    gpu_node_indices: Vec<usize>,
    db_node_indices: Vec<usize>,
    parents_mask: Vec<u64>,
    gpu_parents_mask: Vec<u64>,
    exec_costs: Vec<Vec<f64>>,
    model_init_costs: Vec<Vec<f64>>,
    llm_bonus: Vec<Vec<f64>>,
    node_min_cost: Vec<f64>,
    epoch_penalties: Vec<f64>,
    initial_states: Vec<WorkerState>,
    window_size: usize,
    none_id: i32,
    // Cost-model weights (must match Python self.* in dp.py)
    cpu_load_cost_weight: f64,
    cpu_load_early_weight: f64,
    gpu_cost_max_weight: f64,
    gpu_cost_sum_weight: f64,
    gpu_depth_cost_weight: f64,
    // Toggles
    disable_epoch_batch_cost: bool,
    disable_cpu_load_cost: bool,
    cpu_cost_naive: bool,
    enable_batch_shape_pruning: bool,
    enable_lower_bound_pruning: bool,
    enable_worker_symmetry: bool,
    gpu_batch_slack: usize,
    // Python callbacks (cache multiplier + signature interning table)
    cache_multiplier_fn: Py<PyAny>,
    id_to_signature: Vec<Py<PyAny>>,
    // Pre-computed naive CPU cost per GPU node (= |needed DB ancestors|)
    cpu_dep_counts: Vec<f64>,
    // Per-node CPU cost estimate used to balance CPU workers (Python _cpu_cost_estimate).
    cpu_cost_estimates: Vec<f64>,
    // Per-node profiled latency of HTTP / processor nodes; negative for DB / GPU nodes.
    fixed_cpu_costs: Vec<f64>,
    // CPU sink nodes (feeding no LLM node) and their CPU ancestors.
    cpu_sink_closure: Vec<usize>,
}

fn parse_worker_kind(s: &str) -> PyResult<WorkerKind> {
    match s {
        "gpu" => Ok(WorkerKind::Gpu),
        "cpu" => Ok(WorkerKind::Cpu),
        other => Err(PyRuntimeError::new_err(format!(
            "Unknown worker kind '{}'",
            other
        ))),
    }
}

fn parse_nodes(py: Python<'_>, dict: &Bound<'_, PyDict>) -> PyResult<Vec<NodeSpec>> {
    let nodes_obj = dict_required(dict, "nodes")?;
    let nodes_list = nodes_obj.downcast::<PyList>()?;
    let mut nodes: Vec<NodeSpec> = Vec::with_capacity(nodes_list.len());
    for item in nodes_list.iter() {
        let nd = item.downcast::<PyDict>()?;
        let id: String = dict_required(&nd, "id")?.extract()?;
        let is_gpu: bool = dict_required(&nd, "is_gpu")?.extract()?;
        let model_id: i32 = dict_required(&nd, "model_id")?.extract()?;
        let queries_obj = dict_required(&nd, "queries")?;
        let queries_list = queries_obj.downcast::<PyList>()?;
        let mut queries: Vec<QuerySpec> = Vec::with_capacity(queries_list.len());
        for q_item in queries_list.iter() {
            let qd = q_item.downcast::<PyDict>()?;
            let name: String = dict_required(&qd, "name")?.extract()?;
            let plans_obj = dict_required(&qd, "plans")?;
            let plans_list = plans_obj.downcast::<PyList>()?;
            let mut plans: Vec<PlanChoice> = Vec::with_capacity(plans_list.len());
            for p_item in plans_list.iter() {
                let pd = p_item.downcast::<PyDict>()?;
                let base_cost: f64 = dict_required(&pd, "base_cost")?.extract()?;
                let sig_id: i32 = dict_required(&pd, "sig_id")?.extract()?;
                let choice_obj = dict_required(&pd, "choice_obj")?;
                plans.push(PlanChoice {
                    base_cost,
                    sig_id,
                    choice_obj: choice_obj.unbind(),
                });
            }
            queries.push(QuerySpec { name, plans });
        }
        nodes.push(NodeSpec {
            id,
            is_gpu,
            model_id,
            queries,
        });
    }
    let _ = py;
    Ok(nodes)
}

fn parse_workers(dict: &Bound<'_, PyDict>) -> PyResult<Vec<WorkerSpec>> {
    let ids: Vec<String> = dict_required(dict, "worker_ids")?.extract()?;
    let kinds: Vec<String> = dict_required(dict, "worker_kinds")?.extract()?;
    if ids.len() != kinds.len() {
        return Err(PyRuntimeError::new_err(
            "worker_ids and worker_kinds length mismatch",
        ));
    }
    let mut workers = Vec::with_capacity(ids.len());
    for (id, kind_str) in ids.into_iter().zip(kinds.into_iter()) {
        let kind = parse_worker_kind(&kind_str)?;
        workers.push(WorkerSpec { id, kind });
    }
    Ok(workers)
}

fn parse_initial_states(dict: &Bound<'_, PyDict>) -> PyResult<Vec<WorkerState>> {
    let states_obj = dict_required(dict, "initial_worker_states")?;
    let states_list = states_obj.downcast::<PyList>()?;
    let mut states = Vec::with_capacity(states_list.len());
    for item in states_list.iter() {
        let sd = item.downcast::<PyDict>()?;
        let last_model: i32 = dict_required(&sd, "last_model_id")?.extract()?;
        let last_node: i32 = dict_required(&sd, "last_node_id")?.extract()?;
        states.push(WorkerState {
            last_model,
            last_node,
        });
    }
    Ok(states)
}

fn parse_input(py: Python<'_>, dict: &Bound<'_, PyDict>) -> PyResult<RustInput> {
    let nodes = parse_nodes(py, dict)?;
    let workers = parse_workers(dict)?;
    let gpu_workers: Vec<usize> = dict_required(dict, "gpu_worker_indices")?.extract()?;
    let cpu_workers: Vec<usize> = dict_required(dict, "cpu_worker_indices")?.extract()?;
    let node_worker_options: Vec<Vec<usize>> =
        dict_required(dict, "node_worker_options")?.extract()?;
    let gpu_node_indices: Vec<usize> = dict_required(dict, "gpu_node_indices")?.extract()?;
    let db_node_indices: Vec<usize> = dict_required(dict, "db_node_indices")?.extract()?;
    let parents_mask: Vec<u64> = dict_required(dict, "parents_mask")?.extract()?;
    let gpu_parents_mask: Vec<u64> = dict_required(dict, "gpu_parents_mask")?.extract()?;
    let exec_costs: Vec<Vec<f64>> = dict_required(dict, "exec_costs")?.extract()?;
    let model_init_costs: Vec<Vec<f64>> = dict_required(dict, "model_init_costs")?.extract()?;
    let llm_bonus: Vec<Vec<f64>> = dict_required(dict, "llm_bonus")?.extract()?;
    let node_min_cost: Vec<f64> = dict_required(dict, "node_min_cost")?.extract()?;
    let epoch_penalties: Vec<f64> = dict_required(dict, "epoch_penalties")?.extract()?;
    let initial_states = parse_initial_states(dict)?;
    let window_size: usize = dict_required(dict, "window_size")?.extract()?;
    let none_id: i32 = dict_required(dict, "none_id")?.extract()?;

    // Cost-model weights (keep names in sync with Python self.*).
    let cpu_load_cost_weight: f64 = dict_required_or(dict, &["cpu_load_cost_weight", "db_load_cost_weight"])?.extract()?;
    let cpu_load_early_weight: f64 = dict_optional_f64(dict, "cpu_load_early_weight", 0.0)?;
    let gpu_cost_max_weight: f64 = dict_optional_f64(dict, "gpu_cost_max_weight", 1.0)?;
    let gpu_cost_sum_weight: f64 = dict_optional_f64(dict, "gpu_cost_sum_weight", 0.0)?;
    let gpu_depth_cost_weight: f64 = dict_optional_f64(dict, "gpu_depth_cost_weight", 0.0)?;

    // Toggles.
    let disable_epoch_batch_cost = dict_optional_bool(dict, "disable_epoch_batch_cost", false)?;
    let disable_cpu_load_cost = dict_optional_bool(dict, "disable_cpu_load_cost", false)?;
    let cpu_cost_mode = dict_optional_str(dict, "cpu_cost_mode", "default")?;
    let cpu_cost_naive = cpu_cost_mode == "naive";
    let enable_batch_shape_pruning =
        dict_optional_bool(dict, "enable_batch_shape_pruning", true)?;
    let enable_lower_bound_pruning =
        dict_optional_bool(dict, "enable_lower_bound_pruning", true)?;
    let enable_worker_symmetry = dict_optional_bool(dict, "enable_worker_symmetry", true)?;
    let gpu_batch_slack: usize = match dict.get_item("gpu_batch_slack")? {
        Some(v) => v.extract()?,
        None => 1,
    };

    let cache_multiplier_fn = dict_required(dict, "cache_multiplier_fn")?.unbind();
    let id_to_sig_obj = dict_required(dict, "id_to_signature")?;
    let id_to_sig_list = id_to_sig_obj.downcast::<PyList>()?;
    let mut id_to_signature: Vec<Py<PyAny>> = Vec::with_capacity(id_to_sig_list.len());
    for item in id_to_sig_list.iter() {
        id_to_signature.push(item.unbind());
    }

    let cpu_cost_estimates: Vec<f64> = match dict.get_item("cpu_cost_estimates")? {
        Some(v) => v.extract()?,
        None => Vec::new(),
    };
    let fixed_cpu_costs: Vec<f64> = match dict.get_item("fixed_cpu_costs")? {
        Some(v) => v.extract()?,
        None => Vec::new(),
    };
    let cpu_sink_closure: Vec<usize> = match dict.get_item("cpu_sink_closure")? {
        Some(v) => v.extract()?,
        None => Vec::new(),
    };
    let cpu_dep_counts: Vec<f64> = match dict.get_item("cpu_dep_counts")? {
        Some(v) => v.extract()?,
        None => vec![0.0; nodes.len()],
    };

    Ok(RustInput {
        nodes,
        workers,
        gpu_workers,
        cpu_workers,
        node_worker_options,
        gpu_node_indices,
        db_node_indices,
        parents_mask,
        gpu_parents_mask,
        exec_costs,
        model_init_costs,
        llm_bonus,
        node_min_cost,
        epoch_penalties,
        initial_states,
        window_size,
        none_id,
        cpu_load_cost_weight,
        cpu_load_early_weight,
        gpu_cost_max_weight,
        gpu_cost_sum_weight,
        gpu_depth_cost_weight,
        disable_epoch_batch_cost,
        disable_cpu_load_cost,
        cpu_cost_naive,
        enable_batch_shape_pruning,
        enable_lower_bound_pruning,
        enable_worker_symmetry,
        gpu_batch_slack,
        cache_multiplier_fn,
        id_to_signature,
        cpu_dep_counts,
        cpu_cost_estimates,
        fixed_cpu_costs,
        cpu_sink_closure,
    })
}

// =========================================================================
// Solver
// =========================================================================

/// Helper that returns the offset into ``model_init_costs[node]`` / ``llm_bonus[node]``
/// for a given (model_id|node_id) state. Python passes [none_id, 0, 1, 2, ...]
/// where ``none_id`` lives in slot 0 and real ids occupy ``id + 1``.
fn id_offset(id: i32, none_id: i32) -> usize {
    if id == none_id || id < 0 {
        0
    } else {
        (id as usize) + 1
    }
}

struct Solver {
    input: RustInput,
    all_mask: u64,
    memo: HashMap<SolverKey, Memoized>,
    window_cache: HashMap<(Vec<i32>, i32), f64>,
    global_best: f64,
}

impl Solver {
    fn new(input: RustInput) -> PyResult<Self> {
        if input.nodes.len() > 63 {
            return Err(PyRuntimeError::new_err(
                "Rust DP solver currently supports up to 63 nodes (bitmask).",
            ));
        }
        let all_mask = if input.nodes.is_empty() {
            0
        } else {
            (1u64 << input.nodes.len()) - 1
        };
        Ok(Self {
            input,
            all_mask,
            memo: HashMap::new(),
            window_cache: HashMap::new(),
            global_best: f64::INFINITY,
        })
    }

    fn epoch_penalty(&self, epoch_idx: usize) -> f64 {
        if self.input.epoch_penalties.is_empty() {
            return 1.0;
        }
        if epoch_idx < self.input.epoch_penalties.len() {
            self.input.epoch_penalties[epoch_idx]
        } else {
            *self.input.epoch_penalties.last().unwrap()
        }
    }

    fn is_done(&self, done_mask: u64, node_idx: usize) -> bool {
        (done_mask & (1u64 << node_idx)) != 0
    }

    fn batch_feasible(&self, nodes: &HashSet<usize>, done_mask: u64) -> bool {
        let mut batch_mask = done_mask;
        for n in nodes.iter() {
            batch_mask |= 1u64 << n;
        }
        for n in nodes.iter() {
            let pmask = self.input.parents_mask[*n];
            if (pmask & !batch_mask) != 0 {
                return false;
            }
        }
        true
    }

    // ----------------------------------------------------------------
    // Frontier enumeration
    // ----------------------------------------------------------------

    fn enumerate_gpu_batches(&self, done_mask: u64) -> Vec<Vec<usize>> {
        let max_gpu = std::cmp::max(1, self.input.gpu_workers.len());
        let pending: Vec<usize> = self
            .input
            .gpu_node_indices
            .iter()
            .filter(|idx| !self.is_done(done_mask, **idx))
            .copied()
            .collect();
        if pending.is_empty() {
            return vec![Vec::new()];
        }

        // Topological order over the pending GPU subgraph (only GPU parents
        // matter when choosing the batch shape).
        let pending_set: HashSet<usize> = pending.iter().copied().collect();
        let mut in_deg: HashMap<usize, usize> = HashMap::with_capacity(pending.len());
        for nid in pending.iter() {
            let mut deg = 0usize;
            let pmask = self.input.gpu_parents_mask[*nid];
            for p in pending.iter() {
                if (pmask & (1u64 << p)) != 0 {
                    deg += 1;
                }
            }
            in_deg.insert(*nid, deg);
        }
        let mut queue: Vec<usize> = in_deg
            .iter()
            .filter_map(|(nid, deg)| if *deg == 0 { Some(*nid) } else { None })
            .collect();
        let mut topo: Vec<usize> = Vec::with_capacity(pending.len());
        while let Some(nid) = queue.pop() {
            topo.push(nid);
            for child in pending_set.iter() {
                let pmask = self.input.gpu_parents_mask[*child];
                if (pmask & (1u64 << nid)) != 0 {
                    if let Some(deg) = in_deg.get_mut(child) {
                        if *deg > 0 {
                            *deg -= 1;
                            if *deg == 0 {
                                queue.push(*child);
                            }
                        }
                    }
                }
            }
        }
        if topo.len() != pending.len() {
            topo = pending.clone();
        }

        let target = std::cmp::min(max_gpu, pending.len());
        let (min_r, max_r) = if self.input.enable_batch_shape_pruning {
            (
                std::cmp::max(1, target.saturating_sub(self.input.gpu_batch_slack)),
                target,
            )
        } else {
            (1usize, std::cmp::min(max_gpu, pending.len()))
        };

        let mut results: Vec<Vec<usize>> = vec![Vec::new()];
        // Iterative DFS to avoid hitting recursion limits for wide pending sets.
        let mut current: Vec<usize> = Vec::with_capacity(max_r);
        self.dfs_gpu(&topo, 0, &mut current, 0, done_mask, min_r, max_r, &mut results);
        results
    }

    fn dfs_gpu(
        &self,
        topo: &[usize],
        idx: usize,
        current: &mut Vec<usize>,
        selected_mask: u64,
        done_mask: u64,
        min_r: usize,
        max_r: usize,
        results: &mut Vec<Vec<usize>>,
    ) {
        if idx >= topo.len() {
            let size = current.len();
            if size >= min_r && size <= max_r {
                results.push(current.clone());
            }
            return;
        }
        // Branch 1: skip this node.
        self.dfs_gpu(
            topo,
            idx + 1,
            current,
            selected_mask,
            done_mask,
            min_r,
            max_r,
            results,
        );
        if current.len() >= max_r {
            return;
        }
        let node_idx = topo[idx];
        // GPU parents must already be done or selected.
        let gpm = self.input.gpu_parents_mask[node_idx];
        if (gpm & !(selected_mask | done_mask)) != 0 {
            return;
        }
        current.push(node_idx);
        self.dfs_gpu(
            topo,
            idx + 1,
            current,
            selected_mask | (1u64 << node_idx),
            done_mask,
            min_r,
            max_r,
            results,
        );
        current.pop();
    }

    fn auto_cpu_batch(&self, done_mask: u64, gpu_nodes: &[usize]) -> Vec<usize> {
        if self.input.db_node_indices.is_empty() {
            return Vec::new();
        }
        let mut batch_mask = done_mask;
        for n in gpu_nodes {
            batch_mask |= 1u64 << n;
        }
        let mut needed = self.cpu_needed_for_gpu(gpu_nodes);
        needed.extend(self.input.cpu_sink_closure.iter().copied());
        let mut pending: HashSet<usize> = self
            .input
            .db_node_indices
            .iter()
            .filter(|idx| !self.is_done(done_mask, **idx) && needed.contains(*idx))
            .copied()
            .collect();
        if pending.is_empty() {
            return Vec::new();
        }
        let mut selected: Vec<usize> = Vec::new();
        let mut progressed = true;
        while progressed {
            progressed = false;
            for node_idx in self.input.db_node_indices.iter() {
                if !pending.contains(node_idx) {
                    continue;
                }
                let pmask = self.input.parents_mask[*node_idx];
                if (pmask & !batch_mask) != 0 {
                    continue;
                }
                selected.push(*node_idx);
                pending.remove(node_idx);
                batch_mask |= 1u64 << node_idx;
                progressed = true;
            }
        }
        selected
    }

    fn cpu_needed_for_gpu(&self, gpu_nodes: &[usize]) -> HashSet<usize> {
        let mut needed: HashSet<usize> = HashSet::new();
        if gpu_nodes.is_empty() {
            return needed;
        }
        let mut stack: Vec<usize> = gpu_nodes.to_vec();
        let mut visited: HashSet<usize> = HashSet::new();
        while let Some(node_idx) = stack.pop() {
            if !visited.insert(node_idx) {
                continue;
            }
            let mut pmask = self.input.parents_mask[node_idx];
            while pmask != 0 {
                let parent_idx = pmask.trailing_zeros() as usize;
                pmask &= !(1u64 << parent_idx);
                if !visited.contains(&parent_idx) {
                    stack.push(parent_idx);
                }
                if !self.input.nodes[parent_idx].is_gpu {
                    needed.insert(parent_idx);
                }
            }
        }
        needed
    }

    // ----------------------------------------------------------------
    // Assignment enumeration
    // ----------------------------------------------------------------

    fn gpu_assignments(&self, gpu_nodes: &[usize]) -> Vec<Vec<(usize, usize)>> {
        if gpu_nodes.is_empty() {
            return vec![Vec::new()];
        }
        let mut results: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut current: Vec<(usize, usize)> = Vec::with_capacity(gpu_nodes.len());
        let mut used: HashSet<usize> = HashSet::new();
        self.dfs_gpu_assign(gpu_nodes, 0, &mut current, &mut used, &mut results);
        results
    }

    fn dfs_gpu_assign(
        &self,
        gpu_nodes: &[usize],
        idx: usize,
        current: &mut Vec<(usize, usize)>,
        used: &mut HashSet<usize>,
        results: &mut Vec<Vec<(usize, usize)>>,
    ) {
        if idx >= gpu_nodes.len() {
            results.push(current.clone());
            return;
        }
        let node_idx = gpu_nodes[idx];
        let allowed = &self.input.node_worker_options[node_idx];
        for wid in self.input.gpu_workers.iter() {
            if !allowed.contains(wid) {
                continue;
            }
            if used.contains(wid) {
                continue;
            }
            used.insert(*wid);
            current.push((*wid, node_idx));
            self.dfs_gpu_assign(gpu_nodes, idx + 1, current, used, results);
            current.pop();
            used.remove(wid);
        }
    }

    /// Map CPU nodes to their allowed workers (resource-class isolation via
    /// node_worker_options), least estimated load first; ties fall back to
    /// round-robin (matches Python _cpu_assignments).
    fn cpu_assignments(&self, cpu_nodes: &[usize]) -> Vec<(usize, usize)> {
        if cpu_nodes.is_empty() {
            return Vec::new();
        }
        let workers = if self.input.cpu_workers.is_empty() {
            &self.input.gpu_workers
        } else {
            &self.input.cpu_workers
        };
        if workers.is_empty() {
            return Vec::new();
        }
        let mut load: HashMap<usize, f64> = HashMap::new();
        let mut count: HashMap<usize, usize> = HashMap::new();
        let mut seq = Vec::with_capacity(cpu_nodes.len());
        for n in cpu_nodes.iter() {
            let allowed = self.input.node_worker_options.get(*n);
            let mut eligible: Vec<usize> = workers
                .iter()
                .copied()
                .filter(|w| allowed.map_or(true, |a| a.is_empty() || a.contains(w)))
                .collect();
            if eligible.is_empty() {
                eligible = workers.clone();
            }
            let mut best = eligible[0];
            let mut best_key = (load.get(&best).copied().unwrap_or(0.0), count.get(&best).copied().unwrap_or(0));
            for w in eligible.iter().skip(1) {
                let key = (load.get(w).copied().unwrap_or(0.0), count.get(w).copied().unwrap_or(0));
                if key.0 < best_key.0 || (key.0 == best_key.0 && key.1 < best_key.1) {
                    best = *w;
                    best_key = key;
                }
            }
            let cost = self.input.cpu_cost_estimates.get(*n).copied().unwrap_or(0.0);
            *load.entry(best).or_insert(0.0) += cost;
            *count.entry(best).or_insert(0) += 1;
            seq.push((best, *n));
        }
        seq
    }

    fn worker_sig(&self, wid: usize, st: &WorkerState) -> (u8, i32, i32) {
        let kind = match self.input.workers[wid].kind {
            WorkerKind::Gpu => 1u8,
            WorkerKind::Cpu => 0u8,
        };
        (kind, st.last_model, st.last_node)
    }

    fn dedup_worker_assignments(
        &self,
        assignments: Vec<Vec<(usize, usize)>>,
        worker_states: &[WorkerState],
    ) -> Vec<Vec<(usize, usize)>> {
        let mut seen: HashSet<Vec<((u8, i32, i32), Vec<usize>)>> = HashSet::new();
        let mut uniq: Vec<Vec<(usize, usize)>> = Vec::new();
        for assign in assignments.into_iter() {
            let mut buckets: HashMap<(u8, i32, i32), Vec<usize>> = HashMap::new();
            for (wid, nid) in assign.iter() {
                let sig = self.worker_sig(*wid, &worker_states[*wid]);
                buckets.entry(sig).or_default().push(*nid);
            }
            let mut items: Vec<((u8, i32, i32), Vec<usize>)> = buckets
                .into_iter()
                .map(|(sig, mut nodes)| {
                    nodes.sort_unstable();
                    (sig, nodes)
                })
                .collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            if seen.insert(items) {
                uniq.push(assign);
            }
        }
        uniq
    }

    // ----------------------------------------------------------------
    // Per-node cost + DB query plan enumeration
    // ----------------------------------------------------------------

    fn append_window(&self, window: &[i32], sig_id: i32) -> Vec<i32> {
        if self.input.window_size == 0 {
            return window.to_vec();
        }
        if window.is_empty() {
            if self.input.window_size == 1 {
                return vec![sig_id];
            }
            let mut res = vec![self.input.none_id; self.input.window_size - 1];
            res.push(sig_id);
            return res;
        }
        let mut new_window: Vec<i32> = window.to_vec();
        new_window.push(sig_id);
        if new_window.len() > self.input.window_size {
            new_window = new_window[new_window.len() - self.input.window_size..].to_vec();
        }
        new_window
    }

    fn cache_multiplier(
        &mut self,
        py: Python<'_>,
        window: &[i32],
        sig_id: i32,
        choice_obj: &Py<PyAny>,
    ) -> PyResult<f64> {
        let key = (window.to_vec(), sig_id);
        if let Some(v) = self.window_cache.get(&key) {
            return Ok(*v);
        }
        let items: Vec<PyObject> = window
            .iter()
            .filter_map(|sig| {
                if *sig == self.input.none_id {
                    return None;
                }
                let idx = *sig as usize;
                self.input
                    .id_to_signature
                    .get(idx)
                    .map(|sig_obj| sig_obj.clone_ref(py).into_any())
            })
            .collect();
        let window_obj = PyTuple::new_bound(py, items);
        let mult_obj = self
            .input
            .cache_multiplier_fn
            .call1(py, (window_obj, choice_obj.bind(py)))?;
        let mult: f64 = mult_obj.extract(py)?;
        self.window_cache.insert(key, mult);
        Ok(mult)
    }

    /// Enumerate plan combinations for a single GPU node's DB queries.
    /// Returns ``(query_cost, exit_window, plan_seq)`` triples.
    fn query_plan_options(
        &mut self,
        py: Python<'_>,
        node_idx: usize,
        enter_window: &[i32],
    ) -> PyResult<Vec<(f64, Vec<i32>, Vec<(String, Py<PyAny>)>)>> {
        let queries_len = self.input.nodes[node_idx].queries.len();
        if queries_len == 0 {
            return Ok(vec![(0.0, enter_window.to_vec(), Vec::new())]);
        }
        let mut outcomes: Vec<(f64, Vec<i32>, Vec<(String, Py<PyAny>)>)> =
            vec![(0.0, enter_window.to_vec(), Vec::new())];
        for q_idx in 0..queries_len {
            // Snapshot just the scalar bits + Py refs (cheap clone_ref) so
            // we don't keep a long immutable borrow on self.input.nodes
            // while calling self.cache_multiplier (which is &mut self).
            let (qname, plans_meta) = {
                let q = &self.input.nodes[node_idx].queries[q_idx];
                let meta: Vec<(f64, i32, Py<PyAny>)> = q
                    .plans
                    .iter()
                    .map(|c| (c.base_cost, c.sig_id, c.choice_obj.clone_ref(py)))
                    .collect();
                (q.name.clone(), meta)
            };
            let mut next_outcomes: Vec<(f64, Vec<i32>, Vec<(String, Py<PyAny>)>)> =
                Vec::with_capacity(outcomes.len() * plans_meta.len());
            for (base_cost, window, plan_seq) in outcomes.into_iter() {
                for (p_base, sig_id, choice_obj) in plans_meta.iter() {
                    let mult = self.cache_multiplier(py, &window, *sig_id, choice_obj)?;
                    let q_cost = *p_base * mult;
                    let next_window = self.append_window(&window, *sig_id);
                    let mut new_seq: Vec<(String, Py<PyAny>)> =
                        Vec::with_capacity(plan_seq.len() + 1);
                    for (n, c) in plan_seq.iter() {
                        new_seq.push((n.clone(), c.clone_ref(py)));
                    }
                    new_seq.push((qname.clone(), choice_obj.clone_ref(py)));
                    next_outcomes.push((base_cost + q_cost, next_window, new_seq));
                }
            }
            outcomes = next_outcomes;
        }
        Ok(outcomes)
    }

    /// Apply the CPU-load cost for a sequence of CPU nodes within the same
    /// epoch, threading the cache window through each DB query. Python uses
    /// the cheapest plan greedily here.
    fn apply_cpu_load(
        &mut self,
        py: Python<'_>,
        cpu_nodes: &[usize],
        enter_window: &[i32],
    ) -> PyResult<(f64, HashMap<(usize, String), Py<PyAny>>)> {
        if cpu_nodes.is_empty() {
            return Ok((0.0, HashMap::new()));
        }
        let mut window: Vec<i32> = enter_window.to_vec();
        let mut total_cost = 0.0f64;
        let mut plan_map: HashMap<(usize, String), Py<PyAny>> = HashMap::new();
        for node_idx in cpu_nodes.iter() {
            let fixed = self.input.fixed_cpu_costs.get(*node_idx).copied().unwrap_or(-1.0);
            if fixed >= 0.0 {
                total_cost += fixed;
                continue;
            }
            let queries_len = self.input.nodes[*node_idx].queries.len();
            if queries_len == 0 {
                continue;
            }
            let options = self.query_plan_options(py, *node_idx, &window)?;
            let mut best_cost = f64::INFINITY;
            let mut best_window = window.clone();
            let mut best_seq: Vec<(String, Py<PyAny>)> = Vec::new();
            for (cost, exit_window, plan_seq) in options.into_iter() {
                if cost < best_cost {
                    best_cost = cost;
                    best_window = exit_window;
                    best_seq = plan_seq;
                }
            }
            if best_cost.is_finite() {
                total_cost += best_cost;
                for (qname, choice) in best_seq.into_iter() {
                    plan_map.insert((*node_idx, qname), choice);
                }
                window = best_window;
            }
        }
        Ok((total_cost, plan_map))
    }

    // ----------------------------------------------------------------
    // Depth penalty (matches Python _batch_gpu_depths / _batch_gpu_depth_penalty)
    // ----------------------------------------------------------------

    fn batch_gpu_depth_total(&self, gpu_nodes: &[usize]) -> usize {
        if gpu_nodes.is_empty() {
            return 0;
        }
        let selected: HashSet<usize> = gpu_nodes.iter().copied().collect();
        let mut in_deg: HashMap<usize, usize> = HashMap::with_capacity(gpu_nodes.len());
        for n in gpu_nodes {
            let pmask = self.input.parents_mask[*n];
            let mut deg = 0usize;
            let mut m = pmask;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                m &= !(1u64 << p);
                if selected.contains(&p) {
                    deg += 1;
                }
            }
            in_deg.insert(*n, deg);
        }
        let mut queue: Vec<usize> = in_deg
            .iter()
            .filter_map(|(n, d)| if *d == 0 { Some(*n) } else { None })
            .collect();
        let mut depths: HashMap<usize, usize> = HashMap::with_capacity(gpu_nodes.len());
        for n in queue.iter() {
            depths.insert(*n, 0);
        }
        while let Some(n) = queue.pop() {
            let base = depths.get(&n).copied().unwrap_or(0);
            for c in gpu_nodes.iter() {
                if !selected.contains(c) {
                    continue;
                }
                let pmask = self.input.parents_mask[*c];
                if (pmask & (1u64 << n)) == 0 {
                    continue;
                }
                let d = depths.entry(*c).or_insert(0);
                if base + 1 > *d {
                    *d = base + 1;
                }
                if let Some(deg) = in_deg.get_mut(c) {
                    if *deg > 0 {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push(*c);
                        }
                    }
                }
            }
        }
        gpu_nodes.iter().map(|n| depths.get(n).copied().unwrap_or(0)).sum()
    }

    // ----------------------------------------------------------------
    // Main DP recursion
    // ----------------------------------------------------------------

    fn solve(
        mut self,
        py: Python<'_>,
    ) -> PyResult<(
        f64,
        Vec<(usize, String, String)>,
        HashMap<(String, String), Py<PyAny>>,
    )> {
        let init_states = self.input.initial_states.clone();
        let memo = self.recurse(py, 0, init_states, 0)?;
        let mut schedule_out: Vec<(usize, String, String)> =
            Vec::with_capacity(memo.schedule.len());
        for (epoch, wid_idx, node_idx) in memo.schedule.into_iter() {
            let wid = self.input.workers[wid_idx].id.clone();
            let nid = self.input.nodes[node_idx].id.clone();
            schedule_out.push((epoch, wid, nid));
        }
        let mut plans_out: HashMap<(String, String), Py<PyAny>> =
            HashMap::with_capacity(memo.plans.len());
        for ((node_idx, qname), choice) in memo.plans.into_iter() {
            plans_out.insert((self.input.nodes[node_idx].id.clone(), qname), choice);
        }
        Ok((memo.cost, schedule_out, plans_out))
    }

    /// Canonicalize the per-worker state into a signature-sorted vector
    /// plus a permutation. Mirrors Python's ``_canonical_worker_states``.
    /// ``perm[canon_idx] = original_idx``.
    fn canonical_worker_states(
        &self,
        worker_states: &[WorkerState],
    ) -> (Vec<WorkerCanonSig>, Vec<usize>) {
        let mut indexed: Vec<(WorkerCanonSig, usize)> = worker_states
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let kind = match self.input.workers[i].kind {
                    WorkerKind::Gpu => 1u8,
                    WorkerKind::Cpu => 0u8,
                };
                (
                    WorkerCanonSig {
                        kind,
                        last_model: s.last_model,
                        last_node: s.last_node,
                    },
                    i,
                )
            })
            .collect();
        indexed.sort_by(|a, b| (a.0.clone(), a.1).cmp(&(b.0.clone(), b.1)));
        let canon: Vec<WorkerCanonSig> = indexed.iter().map(|(s, _)| s.clone()).collect();
        let perm: Vec<usize> = indexed.into_iter().map(|(_, i)| i).collect();
        (canon, perm)
    }

    fn recurse(
        &mut self,
        py: Python<'_>,
        done_mask: u64,
        worker_states: Vec<WorkerState>,
        epoch_idx: usize,
    ) -> PyResult<Memoized> {
        if done_mask == self.all_mask {
            return Ok(Memoized {
                cost: 0.0,
                schedule: Vec::new(),
                plans: HashMap::new(),
            });
        }
        let (canon_sigs, perm) = self.canonical_worker_states(&worker_states);
        let key = SolverKey {
            done_mask,
            epoch_idx: epoch_idx as u32,
            workers: canon_sigs,
        };
        // ``inv_perm[original_idx] = canonical_idx``. Used to translate the
        // built schedule (which carries original worker indices) into
        // canonical form for storage; ``perm`` translates the cached
        // schedule the opposite direction on a memo hit.
        let mut inv_perm = vec![0usize; perm.len()];
        for (canon_idx, orig_idx) in perm.iter().enumerate() {
            inv_perm[*orig_idx] = canon_idx;
        }
        if let Some(cached) = self.memo.get(&key) {
            let translated: Vec<(usize, usize, usize)> = cached
                .schedule
                .iter()
                .map(|(e, canon_w, n)| (*e, perm[*canon_w], *n))
                .collect();
            return Ok(Memoized {
                cost: cached.cost,
                schedule: translated,
                plans: clone_plan_map(py, &cached.plans),
            });
        }

        let mut best_cost = f64::INFINITY;
        let mut best_schedule: Vec<(usize, usize, usize)> = Vec::new();
        let mut best_plans: HashMap<(usize, String), Py<PyAny>> = HashMap::new();

        let gpu_batches = self.enumerate_gpu_batches(done_mask);

        for gpu_nodes in gpu_batches.iter() {
            let cpu_nodes = self.auto_cpu_batch(done_mask, gpu_nodes);
            if gpu_nodes.is_empty() && cpu_nodes.is_empty() {
                continue;
            }
            let mut combined: HashSet<usize> = HashSet::with_capacity(gpu_nodes.len() + cpu_nodes.len());
            combined.extend(gpu_nodes.iter().copied());
            combined.extend(cpu_nodes.iter().copied());
            if !self.batch_feasible(&combined, done_mask) {
                continue;
            }

            let depth_total = if self.input.disable_epoch_batch_cost
                || self.input.gpu_depth_cost_weight <= 0.0
            {
                0usize
            } else {
                self.batch_gpu_depth_total(gpu_nodes)
            };
            let depth_penalty =
                self.input.gpu_depth_cost_weight * depth_total as f64;

            let epoch_pen = if self.input.disable_epoch_batch_cost {
                0.0
            } else {
                self.epoch_penalty(epoch_idx)
            };

            let cpu_load_weight = if self.input.disable_cpu_load_cost {
                0.0
            } else if self.input.cpu_load_early_weight > 0.0 {
                self.input.cpu_load_cost_weight
                    * (1.0 + self.input.cpu_load_early_weight / (1.0 + epoch_idx as f64))
            } else {
                self.input.cpu_load_cost_weight
            };

            let naive_cpu_cost: Option<f64> = if self.input.cpu_cost_naive {
                Some(
                    gpu_nodes
                        .iter()
                        .map(|n| self.input.cpu_dep_counts[*n])
                        .sum(),
                )
            } else {
                None
            };

            let mut gpu_assigns = self.gpu_assignments(gpu_nodes);
            if self.input.enable_worker_symmetry {
                gpu_assigns = self.dedup_worker_assignments(gpu_assigns, &worker_states);
            }
            let cpu_assign = self.cpu_assignments(&cpu_nodes);

            let mut new_done = done_mask;
            for n in combined.iter() {
                new_done |= 1u64 << n;
            }

            for g_assign in gpu_assigns.iter() {
                if g_assign.is_empty() && cpu_assign.is_empty() {
                    continue;
                }
                // Enumerate per-node plan choices, accumulating costs.
                let outcomes =
                    self.assignment_outcomes(py, g_assign, &cpu_nodes, &worker_states)?;
                for (gpu_max, gpu_sum, cpu_extra, next_states, batch_plans) in outcomes {
                    let cpu_load_cost = naive_cpu_cost.unwrap_or(cpu_extra);
                    let gpu_cost = self.input.gpu_cost_max_weight * gpu_max
                        + self.input.gpu_cost_sum_weight * gpu_sum;
                    let epoch_cost = epoch_pen
                        + gpu_cost
                        + cpu_load_weight * cpu_load_cost
                        + depth_penalty;

                    if self.input.enable_lower_bound_pruning && best_cost.is_finite() {
                        let lb = self.lower_bound_remaining(new_done, epoch_idx + 1);
                        if epoch_cost + lb >= best_cost {
                            continue;
                        }
                    }

                    let sub = self.recurse(py, new_done, next_states.clone(), epoch_idx + 1)?;
                    let total = epoch_cost + sub.cost;
                    if total < best_cost {
                        best_cost = total;
                        if total < self.global_best {
                            self.global_best = total;
                        }
                        let mut sched: Vec<(usize, usize, usize)> =
                            Vec::with_capacity(g_assign.len() + cpu_assign.len() + sub.schedule.len());
                        for (w, n) in g_assign.iter() {
                            sched.push((epoch_idx, *w, *n));
                        }
                        for (w, n) in cpu_assign.iter() {
                            sched.push((epoch_idx, *w, *n));
                        }
                        for s in sub.schedule.iter() {
                            sched.push(*s);
                        }
                        best_schedule = sched;
                        let mut merged = sub.plans;
                        for ((nid, qname), choice) in batch_plans.iter() {
                            merged.insert((*nid, qname.clone()), choice.clone_ref(py));
                        }
                        best_plans = merged;
                    }
                }
            }
        }

        if !best_cost.is_finite() {
            return Err(PyRuntimeError::new_err(
                "Rust DP failed to find a feasible schedule.",
            ));
        }
        // Store schedule in canonical-worker-idx form so future memo
        // hits via a different worker permutation can translate to their
        // own labels via ``perm`` on lookup.
        let canon_schedule: Vec<(usize, usize, usize)> = best_schedule
            .iter()
            .map(|(e, orig_w, n)| (*e, inv_perm[*orig_w], *n))
            .collect();
        let to_store = Memoized {
            cost: best_cost,
            schedule: canon_schedule,
            plans: clone_plan_map(py, &best_plans),
        };
        let to_return = Memoized {
            cost: best_cost,
            schedule: best_schedule,
            plans: clone_plan_map(py, &best_plans),
        };
        self.memo.insert(key, to_store);
        Ok(to_return)
    }

    fn assignment_outcomes(
        &mut self,
        py: Python<'_>,
        assign: &[(usize, usize)],
        cpu_nodes: &[usize],
        worker_states: &[WorkerState],
    ) -> PyResult<
        Vec<(
            f64,
            f64,
            f64,
            Vec<WorkerState>,
            HashMap<(usize, String), Py<PyAny>>,
        )>,
    > {
        // Recursive DFS over the GPU assignment, threading worker costs +
        // cache window + acc plan map. CPU load is applied at the leaf.
        let mut results: Vec<(
            f64,
            f64,
            f64,
            Vec<WorkerState>,
            HashMap<(usize, String), Py<PyAny>>,
        )> = Vec::new();
        let mut states: Vec<WorkerState> = worker_states.to_vec();
        let mut worker_costs: Vec<f64> = vec![0.0; self.input.workers.len()];
        let mut acc_plans: HashMap<(usize, String), Py<PyAny>> = HashMap::new();
        self.dfs_outcomes(
            py,
            assign,
            cpu_nodes,
            0,
            &mut states,
            &mut worker_costs,
            &mut acc_plans,
            0.0,
            Vec::new(),
            &mut results,
        )?;
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_outcomes(
        &mut self,
        py: Python<'_>,
        assign: &[(usize, usize)],
        cpu_nodes: &[usize],
        idx: usize,
        states: &mut Vec<WorkerState>,
        worker_costs: &mut Vec<f64>,
        acc_plans: &mut HashMap<(usize, String), Py<PyAny>>,
        cpu_load_cost: f64,
        window: Vec<i32>,
        results: &mut Vec<(
            f64,
            f64,
            f64,
            Vec<WorkerState>,
            HashMap<(usize, String), Py<PyAny>>,
        )>,
    ) -> PyResult<()> {
        if idx >= assign.len() {
            let (cpu_extra, cpu_plans) = self.apply_cpu_load(py, cpu_nodes, &window)?;
            let gpu_max = self
                .input
                .gpu_workers
                .iter()
                .map(|w| worker_costs[*w])
                .fold(0.0f64, f64::max);
            let gpu_sum: f64 = self.input.gpu_workers.iter().map(|w| worker_costs[*w]).sum();
            let mut merged_plans = clone_plan_map(py, acc_plans);
            for (k, v) in cpu_plans.into_iter() {
                merged_plans.insert(k, v);
            }
            results.push((
                gpu_max,
                gpu_sum,
                cpu_load_cost + cpu_extra,
                states.clone(),
                merged_plans,
            ));
            return Ok(());
        }
        let (worker_idx, node_idx) = assign[idx];
        let prev_state = states[worker_idx].clone();
        let prev_cost = worker_costs[worker_idx];

        let is_gpu = self.input.nodes[node_idx].is_gpu;
        if !is_gpu {
            // Non-GPU nodes: cost & window untouched (CPU auto-fill).
            self.dfs_outcomes(
                py,
                assign,
                cpu_nodes,
                idx + 1,
                states,
                worker_costs,
                acc_plans,
                cpu_load_cost,
                window,
                results,
            )?;
            return Ok(());
        }

        let exec_cost = self.input.exec_costs[node_idx][worker_idx];
        let model_off = id_offset(prev_state.last_model, self.input.none_id);
        let model_cost = self.input.model_init_costs[node_idx]
            .get(model_off)
            .copied()
            .unwrap_or(0.0);
        let bonus_off = id_offset(prev_state.last_node, self.input.none_id);
        let bonus = self.input.llm_bonus[node_idx]
            .get(bonus_off)
            .copied()
            .unwrap_or(1.0);
        let bonus = if bonus <= 0.0 { 1.0 } else { bonus };
        let base_cost = exec_cost * bonus + model_cost;

        let model_id_val = self.input.nodes[node_idx].model_id;
        let queries_len = self.input.nodes[node_idx].queries.len();

        if queries_len == 0 {
            states[worker_idx] = WorkerState {
                last_model: model_id_val,
                last_node: node_idx as i32,
            };
            worker_costs[worker_idx] = prev_cost + base_cost;
            self.dfs_outcomes(
                py,
                assign,
                cpu_nodes,
                idx + 1,
                states,
                worker_costs,
                acc_plans,
                cpu_load_cost,
                window.clone(),
                results,
            )?;
            states[worker_idx] = prev_state;
            worker_costs[worker_idx] = prev_cost;
            return Ok(());
        }

        let options = self.query_plan_options(py, node_idx, &window)?;
        for (q_cost, exit_window, plan_seq) in options.into_iter() {
            states[worker_idx] = WorkerState {
                last_model: model_id_val,
                last_node: node_idx as i32,
            };
            worker_costs[worker_idx] = prev_cost + base_cost;
            for (qname, choice) in plan_seq.iter() {
                acc_plans.insert((node_idx, qname.clone()), choice.clone_ref(py));
            }
            self.dfs_outcomes(
                py,
                assign,
                cpu_nodes,
                idx + 1,
                states,
                worker_costs,
                acc_plans,
                cpu_load_cost + q_cost,
                exit_window,
                results,
            )?;
            for (qname, _) in plan_seq.iter() {
                acc_plans.remove(&(node_idx, qname.clone()));
            }
            states[worker_idx] = prev_state.clone();
            worker_costs[worker_idx] = prev_cost;
        }
        Ok(())
    }

    /// Lower bound on the remaining cost, used for pruning when
    /// ``enable_lower_bound_pruning`` is set:
    ///
    ///   lb = penalty_lb + max(load_lb, cp_lb)
    ///
    /// where ``load_lb = max_w * gpu_min_sum / M + sum_w * gpu_min_sum``
    /// and ``cp_lb = max_w * critical_path_depth * min_node_cost``.
    ///
    /// This bound is not kept in sync with the Python solver's
    /// ``_lower_bound_remaining``, and ``DPSolver._build_rust_input`` always
    /// sends ``enable_lower_bound_pruning = False``, so the Rust search runs
    /// without lower-bound pruning.
    fn lower_bound_remaining(&self, done_mask: u64, epoch_idx: usize) -> f64 {
        if !self.input.enable_lower_bound_pruning {
            return 0.0;
        }
        let remaining_gpu: Vec<usize> = self
            .input
            .gpu_node_indices
            .iter()
            .filter(|i| !self.is_done(done_mask, **i))
            .copied()
            .collect();
        let remaining_cpu_present = self
            .input
            .db_node_indices
            .iter()
            .any(|i| !self.is_done(done_mask, *i));
        if remaining_gpu.is_empty() && !remaining_cpu_present {
            return 0.0;
        }
        let m_gpu = std::cmp::max(1, self.input.gpu_workers.len());
        let min_epoch_gpu = if remaining_gpu.is_empty() {
            0
        } else {
            (remaining_gpu.len() + m_gpu - 1) / m_gpu
        };
        let min_epoch_cpu = if remaining_cpu_present { 1 } else { 0 };
        let min_epochs = std::cmp::max(min_epoch_gpu, min_epoch_cpu);

        let gpu_min_sum: f64 = remaining_gpu
            .iter()
            .map(|i| self.input.node_min_cost[*i])
            .sum();
        let load_lb = self.input.gpu_cost_max_weight * (gpu_min_sum / (m_gpu as f64))
            + self.input.gpu_cost_sum_weight * gpu_min_sum;

        let cp_lb = if !remaining_gpu.is_empty() {
            let cp_depth = self.remaining_gpu_critical_depth(&remaining_gpu);
            if cp_depth > 0 {
                let min_per_node = remaining_gpu
                    .iter()
                    .map(|i| self.input.node_min_cost[*i])
                    .fold(f64::INFINITY, f64::min);
                self.input.gpu_cost_max_weight * (cp_depth as f64) * min_per_node
            } else {
                0.0
            }
        } else {
            0.0
        };

        let mut penalty_lb = 0.0;
        if !self.input.disable_epoch_batch_cost {
            for i in 0..min_epochs {
                penalty_lb += self.epoch_penalty(epoch_idx + i);
            }
        }
        penalty_lb + load_lb.max(cp_lb)
    }

    /// Longest dependency chain (in nodes) restricted to the remaining
    /// GPU subgraph. Depth 1 = single node with no remaining-GPU parent.
    fn remaining_gpu_critical_depth(&self, remaining_gpu: &[usize]) -> usize {
        if remaining_gpu.is_empty() {
            return 0;
        }
        let node_set: HashSet<usize> = remaining_gpu.iter().copied().collect();
        let mut depth_cache: HashMap<usize, usize> = HashMap::with_capacity(remaining_gpu.len());
        // Iterative DFS to avoid Rust recursion through &self method on stack.
        fn chain(
            solver: &Solver,
            nid: usize,
            node_set: &HashSet<usize>,
            cache: &mut HashMap<usize, usize>,
        ) -> usize {
            if let Some(v) = cache.get(&nid) {
                return *v;
            }
            let mut best = 1usize;
            let mut pmask = solver.input.parents_mask[nid];
            while pmask != 0 {
                let p = pmask.trailing_zeros() as usize;
                pmask &= !(1u64 << p);
                if node_set.contains(&p) {
                    let cand = 1 + chain(solver, p, node_set, cache);
                    if cand > best {
                        best = cand;
                    }
                }
            }
            cache.insert(nid, best);
            best
        }
        remaining_gpu
            .iter()
            .map(|n| chain(self, *n, &node_set, &mut depth_cache))
            .max()
            .unwrap_or(0)
    }
}

fn clone_plan_map(
    py: Python<'_>,
    map: &HashMap<(usize, String), Py<PyAny>>,
) -> HashMap<(usize, String), Py<PyAny>> {
    let mut out: HashMap<(usize, String), Py<PyAny>> = HashMap::with_capacity(map.len());
    for (k, v) in map.iter() {
        out.insert(k.clone(), v.clone_ref(py));
    }
    out
}

// =========================================================================
// pyo3 entry point
// =========================================================================

#[pyfunction]
fn solve<'py>(
    py: Python<'py>,
    input: &Bound<'py, PyAny>,
) -> PyResult<(f64, Vec<(usize, String, String)>, Py<PyDict>)> {
    let dict = input.downcast::<PyDict>()?;
    let parsed = parse_input(py, dict)?;
    let solver = Solver::new(parsed)?;
    let (cost, schedule, plans) = solver.solve(py)?;
    let out_dict = PyDict::new_bound(py);
    for ((nid, qname), choice) in plans.into_iter() {
        let key = PyTuple::new_bound(py, [nid.into_py(py), qname.into_py(py)]);
        out_dict.set_item(key, choice)?;
    }
    Ok((cost, schedule, out_dict.unbind()))
}

#[pymodule]
fn _dp_core_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    Ok(())
}
