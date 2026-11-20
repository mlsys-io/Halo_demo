from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml

from .models import (
    DBQuery,
    Edge,
    GraphSpec,
    GraphValidationError,
    Node,
    QueryPlanOption,
    is_llm_engine,
)
from .loops import LOOP_KEY, continue_to_active
from .utils import as_bool


# ``Node.raw`` key: the inputs of an LLM operator that are its own SQL results (its pre-LLM ``db_queries``), in declaration order.
SQL_INPUTS_KEY = "sql_inputs"

# Ids the scheduler uses for its own control messages (``__STOP__``, ``__CONFIG__``, ``__LOADED__``, ``__WAKE__``);
# every id of the form ``__name__`` is reserved for such use.
RESERVED_NODE_IDS = frozenset({"__STOP__", "__CONFIG__", "__LOADED__", "__WAKE__"})


def is_reserved_node_id(node_id: Any) -> bool:
    text = str(node_id)
    return text in RESERVED_NODE_IDS or (len(text) > 4 and text.startswith("__") and text.endswith("__"))


_IDENTITY_MAPPING = re.compile(r"^\s*\{\{\s*([^{}\s|]+)\s*\}\}\s*$")


def _is_identity_mapping(key: str, value: Any) -> bool:
    if value == key:
        return True
    match = _IDENTITY_MAPPING.match(str(value))
    return bool(match) and match.group(1) == key


class GraphTemplateParser:
    """Parses a YAML template into strongly typed graph objects."""

    def __init__(self, template_path: Path):
        self.template_path = Path(template_path)
        self._loop_rounds: List[List[List[str]]] = []  # per unrolled loop: the body copies of each round

    def parse(self) -> GraphSpec:
        data = yaml.safe_load(self.template_path.read_text())
        if not isinstance(data, dict) or "graph" not in data:
            raise GraphValidationError("Expected top-level 'graph' entry in template.")
        graph_data = data["graph"]
        name = graph_data.get("name", "unnamed")
        description = graph_data.get("description", "")
        nodes = self._parse_nodes(graph_data.get("nodes", []))
        edges = self._parse_edges(graph_data.get("edges", []))
        self._loop_rounds = []
        nodes, edges = self._unroll_loops(nodes, edges, graph_data.get("loops", []))
        nodes, edges = self._expand_embedded_calls(nodes, edges)
        edges = self._fence_loop_rounds(nodes, edges, self._loop_rounds)
        return GraphSpec(name=name, description=description, nodes=nodes, edges=edges)

    def _parse_nodes(self, nodes: Iterable[Dict[str, Any]]) -> Dict[str, Node]:
        parsed: Dict[str, Node] = {}
        for node in nodes:
            node_id = node.get("id")
            if not node_id:
                raise GraphValidationError("Every node must have an 'id'.")
            if is_reserved_node_id(node_id):
                raise GraphValidationError(
                    f"Node id '{node_id}' is reserved: ids that start and end with a double underscore "
                    f"(e.g. {', '.join(sorted(RESERVED_NODE_IDS))}) are used for scheduler control messages."
                )
            if node_id in parsed:
                raise GraphValidationError(f"Duplicate node id '{node_id}'.")
            db_queries = tuple(
                DBQuery(
                    name=query.get("name", "unnamed"),
                    sql=query.get("sql", ""),  # as written: a result echoes the statement text, which the baselines send verbatim
                    parameters=dict(query.get("parameters", {})),
                    post_llm=bool(query.get("post_llm", False)),
                    result_mappings=dict(query.get("result_mappings", {})),
                    required_inputs=tuple(query.get("required_inputs", [])),
                    param_types=dict(query.get("param_types", {})),
                    plans=tuple(self._parse_query_plans(query.get("plans", []))),
                    coalesce=as_bool(query.get("coalesce", True)),
                )
                for query in node.get("db_queries", [])
            )
            parsed[node_id] = Node(
                id=node_id,
                type=node.get("type", "inference"),
                engine=node.get("engine"),
                model=node.get("model"),
                system_prompt=node.get("system_prompt"),
                inputs=tuple(node.get("inputs", [])),
                outputs=tuple(node.get("outputs", [])),
                db_queries=db_queries,
                raw=dict(node),
            )
        return parsed

    def _parse_query_plans(self, plans: Iterable[Dict[str, Any]]) -> List[QueryPlanOption]:
        parsed: List[QueryPlanOption] = []
        for idx, plan in enumerate(plans):
            plan_id = plan.get("id") or f"plan_{idx}"
            description = plan.get("description", plan_id)
            settings = dict(plan.get("settings", {}))
            parsed.append(QueryPlanOption(id=plan_id, description=description, settings=settings))
        return parsed

    def _parse_edges(self, edges: Iterable[Dict[str, Any]]) -> List[Edge]:
        parsed_edges: List[Edge] = []
        for edge in edges:
            source = edge.get("from")
            target = edge.get("to")
            if not source or not target:
                raise GraphValidationError("Edge entries must have 'from' and 'to'.")
            mapping = edge.get("mapping") or {}
            if not isinstance(mapping, dict):
                raise GraphValidationError(f"Edge {source}->{target}: 'mapping' must be a mapping.")
            for key, value in mapping.items():
                # Data flows by name through the shared context; a renaming edge would silently do nothing.
                if not _is_identity_mapping(str(key), value):
                    raise GraphValidationError(
                        f"Edge {source}->{target}: mapping {key!r}: {value!r} renames a value, which edges do not "
                        f"support (only identity mappings, 'x: x' or 'x: \"{{{{ x }}}}\"', are accepted)."
                    )
            parsed_edges.append(Edge(source=source, target=target))
        return parsed_edges

    def _unroll_loops(
        self,
        nodes: Dict[str, Node],
        edges: List[Edge],
        loops: Iterable[Dict[str, Any]],
    ) -> Tuple[Dict[str, Node], List[Edge]]:
        """Unroll bounded loops (e.g. a critic--writer loop) into a static DAG.

        A loop lists its body ``nodes`` in iteration order and a bound
        ``max_iterations``; edges among body nodes that point backwards in that
        order are its back edges. The body is copied once per iteration (the first
        keeps the original ids, later copies get an ``__iter<i>`` suffix): back
        edges link iteration i to i+1, edges into the body feed every iteration,
        and edges out of the body leave from the last iteration.

        Early exit (optional, ``exit_when``)::

            loops:
              - nodes: [writer, critic]
                max_iterations: 3
                exit_when: {node: critic, output: verdict, regex: "^\\s*APPROVED"}   # or equals: APPROVED
                expected_continue: [0.7, 0.4]     # optional planner prior, or continue_rate: 0.6

        ``exit_when`` names a body node, one of its ``outputs`` and exactly one of ``equals``
        (the stripped output text equals the constant) or ``regex`` (``re.search``): a
        deterministic predicate on one output. It is evaluated per query instance after the
        node finishes in iteration i (i < max_iterations - 1). Where it holds, every operator
        of iterations i+1.. is skipped for that instance (no LLM call, no tool call); the
        operators after the loop read the outputs of the last executed iteration (the copies
        of an iteration write the same context keys, so nothing is copied). The result is
        what a per-instance ``while`` loop bounded by ``max_iterations`` produces; instances
        that never satisfy the predicate run all rounds. To keep an iteration-(i+1) operator
        from starting before the predicate of iteration i is known (a tool that reads only
        loop inputs would otherwise run speculatively), every operator of iteration i+1
        gets a control edge from the exit node of iteration i, and every consumer after the loop gets one from
        every copy of every body node (an instance that exited early has its last outputs in an earlier copy).
        Every copy is tagged with
        ``raw["loop"] = {id, iter, max, expected_active[, exit]}`` (see ``halo.loops``).

        ``expected_continue[k-1]`` (or the scalar ``continue_rate``) is the prior probability
        that an instance which ran round k does not exit after it; the planner costs round k
        for ``N * prod(p_1..p_{k-1})`` instances instead of N. Without a prior the planner uses N.
        """
        for loop_no, loop in enumerate(loops or []):
            body = list(loop.get("nodes", []))
            bound = int(loop.get("max_iterations", 1))
            missing = [node_id for node_id in body if node_id not in nodes]
            if not body or missing or bound < 1:
                raise GraphValidationError(
                    f"A loop needs existing body nodes and max_iterations >= 1 (got {body}, {bound})."
                )
            order = {node_id: idx for idx, node_id in enumerate(body)}
            loop_id = str(loop.get("id") or f"loop{loop_no}")
            exit_spec = self._parse_exit_when(loop.get("exit_when"), body, nodes)
            active = self._expected_active(loop, bound, exit_spec)

            def copy_id(node_id: str, it: int) -> str:
                return node_id if it == 0 or node_id not in order else f"{node_id}__iter{it}"

            def link(edge: Edge, src_it: int, dst_it: int) -> Edge:
                return Edge(copy_id(edge.source, src_it), copy_id(edge.target, dst_it))

            internal = [e for e in edges if e.source in order and e.target in order]
            back = [e for e in internal if order[e.target] <= order[e.source]]
            forward = [e for e in internal if order[e.target] > order[e.source]]
            entering = [e for e in edges if e.source not in order and e.target in order]
            leaving = [e for e in edges if e.source in order and e.target not in order]
            unrolled = [e for e in edges if e.source not in order and e.target not in order]
            nodes = dict(nodes)
            base = {node_id: nodes[node_id] for node_id in body}
            for it in range(bound):
                if it:
                    for node_id in body:
                        new_id = copy_id(node_id, it)
                        raw = {**base[node_id].raw, "id": new_id} if "id" in base[node_id].raw else dict(base[node_id].raw)
                        nodes[new_id] = replace(base[node_id], id=new_id, raw=raw)
                if exit_spec is not None:
                    for node_id in body:
                        copy = nodes[copy_id(node_id, it)]
                        info: Dict[str, Any] = {
                            "id": loop_id, "iter": it, "max": bound, "expected_active": active[it],
                        }
                        if node_id == exit_spec["node"] and it + 1 < bound:
                            info["exit"] = {k: v for k, v in exit_spec.items() if k != "node"}
                        nodes[copy.id] = replace(copy, raw={**copy.raw, LOOP_KEY: info})
                unrolled += [link(e, it, it) for e in forward + entering]
                if it + 1 < bound:
                    unrolled += [link(e, it, it + 1) for e in back]
                    if exit_spec is not None:
                        have = {(e.source, e.target) for e in unrolled}
                        src = copy_id(exit_spec["node"], it)
                        unrolled += [
                            Edge(src, copy_id(node_id, it + 1))
                            for node_id in body
                            if (src, copy_id(node_id, it + 1)) not in have
                        ]
            self._loop_rounds.append([[copy_id(node_id, it) for node_id in body] for it in range(bound)])
            unrolled += [link(e, bound - 1, bound - 1) for e in leaving]
            if exit_spec is not None:
                # An instance that exits after iteration i has its last outputs in iteration i, not in the
                # last copy: every consumer after the loop waits for every copy of every body node.
                have = {(e.source, e.target) for e in unrolled}
                unrolled += [
                    Edge(copy_id(node_id, it), target)
                    for target in dict.fromkeys(e.target for e in leaving)
                    for it in range(bound)
                    for node_id in body
                    if (copy_id(node_id, it), target) not in have
                ]
            edges = unrolled
        return nodes, edges

    @staticmethod
    def _fence_loop_rounds(nodes: Dict[str, Node], edges: List[Edge], loop_rounds: List[List[List[str]]]) -> List[Edge]:
        """Serial semantics of a loop: round k runs completely before round k+1 starts. The copies of a round write the
        same context keys, so a round-k operator that is not upstream of the exit node (a post-LLM tool, a logger)
        must not run while round k+1 does: its write could land after, and replace, the value of the later round.
        Every operator of round k+1 that has no predecessor inside its own round (the entry operators, with the
        CPU operators split out of the body nodes) therefore waits for every operator of round k that has no
        successor inside its own round (the sinks); transitivity covers the rest. Runs after the embedded calls are
        split out, so the post-LLM tools and statements are part of their round."""
        edges = list(edges)
        for rounds in loop_rounds:
            members = [
                {n for n, node in nodes.items() if n in ids or node.raw.get("parent") in ids}
                for ids in map(set, rounds)
            ]
            for k in range(len(rounds) - 1):
                have = {(e.source, e.target) for e in edges}
                this, nxt = members[k], members[k + 1]
                sinks = [n for n in this if not any(s == n and t in this for s, t in have)]
                entries = [n for n in nxt if not any(t == n and s in nxt for s, t in have)]
                edges += [
                    Edge(src, dst)
                    for src in sorted(sinks)
                    for dst in sorted(entries)
                    if (src, dst) not in have
                ]
        return edges

    @staticmethod
    def _parse_exit_when(spec: Any, body: List[str], nodes: Dict[str, Node]) -> Dict[str, Any] | None:
        if spec is None:
            return None
        if not isinstance(spec, dict):
            raise GraphValidationError("exit_when must be a mapping {node, output, equals|regex}.")
        node_id, output = spec.get("node"), spec.get("output")
        if node_id not in body:
            raise GraphValidationError(f"exit_when.node {node_id!r} must be a node of the loop body {body}.")
        if output not in nodes[node_id].outputs:
            raise GraphValidationError(f"exit_when.output {output!r} is not an output of node {node_id!r}.")
        kinds = [k for k in ("equals", "regex") if k in spec]
        if len(kinds) != 1:
            raise GraphValidationError("exit_when needs exactly one of 'equals' or 'regex'.")
        result: Dict[str, Any] = {"node": node_id, "output": output, kinds[0]: str(spec[kinds[0]])}
        if kinds[0] == "regex":
            try:
                re.compile(result["regex"])
            except re.error as exc:
                raise GraphValidationError(f"exit_when.regex does not compile: {exc}") from exc
        return result

    @staticmethod
    def _expected_active(loop: Dict[str, Any], bound: int, exit_spec: Dict[str, Any] | None) -> List[float | None]:
        """Per-iteration expected active fraction from the optional prior (None: no prior)."""
        listed, scalar = loop.get("expected_continue"), loop.get("continue_rate")
        if listed is None and scalar is None:
            return [None] * bound
        if exit_spec is None:
            raise GraphValidationError("expected_continue / continue_rate need an exit_when.")
        if listed is not None and scalar is not None:
            raise GraphValidationError("Give expected_continue or continue_rate, not both.")
        rates = [float(p) for p in (listed if listed is not None else [scalar])]
        try:
            return list(continue_to_active(rates, bound))
        except ValueError as exc:
            raise GraphValidationError(str(exc)) from exc

    def _expand_embedded_calls(
        self,
        nodes: Dict[str, Node],
        edges: List[Edge],
    ) -> Tuple[Dict[str, Node], List[Edge]]:
        """Split DB queries and tool calls embedded in a node into standalone CPU nodes.

        A node may declare ``db_queries`` and ``tool_calls`` (entries with a ``name``,
        a ``kind`` of ``http`` or ``processor``, and that tool's own fields, e.g.
        ``sleep_s`` / ``url`` or ``processor`` / ``config``). For each of them:
        - a pre-LLM call (default) becomes a node fed by the original node's parents
          and feeding the node, whose inputs gain the call's outputs;
        - a ``post_llm: true`` call becomes a node that depends on the node and
          consumes its outputs (listed first, so processors that read their first
          input see the LLM output).
        Pre-LLM calls depend only on the node's own parents, never on each other;
        a tool call may set its own ``inputs``.
        """
        new_nodes: Dict[str, Node] = {}
        new_edges: List[Edge] = list(edges)

        incoming: Dict[str, List[Edge]] = {}
        for edge in edges:
            incoming.setdefault(edge.target, []).append(edge)

        def unique_node_id(base: str) -> str:
            candidate = base
            suffix = 1
            while candidate in nodes or candidate in new_nodes:
                candidate = f"{base}_{suffix}"
                suffix += 1
            return candidate

        for node_id, node in nodes.items():
            calls = node.raw.get("tool_calls") or []
            if not node.db_queries and not calls:
                new_nodes[node_id] = node
                continue
            pre_calls: List[Dict[str, Any]] = []
            post_calls: List[Dict[str, Any]] = []
            # CPU operators split out of a loop-body node belong to the same iteration (never the exit test).
            loop_tag: Dict[str, Any] = {}
            if isinstance(node.raw.get(LOOP_KEY), dict):
                loop_tag = {LOOP_KEY: {k: v for k, v in node.raw[LOOP_KEY].items() if k != "exit"}}
            for call in calls:
                if not isinstance(call, dict) or not call.get("name"):
                    raise GraphValidationError(f"Node '{node_id}': every tool call needs a 'name'.")
                if call.get("kind", "http") not in ("http", "processor"):
                    raise GraphValidationError(
                        f"Node '{node_id}': tool call kind must be 'http' or 'processor' (got {call.get('kind')!r})."
                    )
                (post_calls if as_bool(call.get("post_llm", False)) else pre_calls).append(call)

            pre_queries = [q for q in node.db_queries if not q.post_llm]
            post_queries = [q for q in node.db_queries if q.post_llm]

            # The LLM node's inputs gain the pre-LLM outputs so prompts can consume them.
            added_inputs: List[str] = []
            for q in pre_queries:
                added_inputs.append(q.name)
                added_inputs.extend(q.result_mappings.keys())
            added_inputs.extend(c["name"] for c in pre_calls)
            new_nodes[node_id] = Node(
                id=node_id,
                type=node.type,
                engine=node.engine,
                model=node.model,
                system_prompt=node.system_prompt,
                inputs=tuple(dict.fromkeys(list(node.inputs) + added_inputs)),
                outputs=node.outputs,
                db_queries=tuple(),  # DB work is split out
                # the inputs that are this operator's own SQL results, in ``db_queries`` order (the prompt labels them [DB::...])
                raw={**{k: v for k, v in node.raw.items() if k != "tool_calls"},
                     **({SQL_INPUTS_KEY: [q.name for q in pre_queries]} if pre_queries else {})},
            )

            def add_pre(cpu_node: Node) -> None:
                new_nodes[cpu_node.id] = cpu_node
                for edge in incoming.get(node_id, []):
                    new_edges.append(Edge(source=edge.source, target=cpu_node.id))
                new_edges.append(Edge(source=cpu_node.id, target=node_id))

            def add_post(cpu_node: Node) -> None:
                new_nodes[cpu_node.id] = cpu_node
                new_edges.append(Edge(source=node_id, target=cpu_node.id))

            def db_node(query: DBQuery, stage: str, inputs: Tuple[str, ...]) -> Node:
                return Node(
                    id=unique_node_id(f"{node_id}__{stage}__{query.name}"),
                    type="db_query",
                    engine="db",
                    model=None,
                    system_prompt=None,
                    inputs=inputs,
                    outputs=tuple(dict.fromkeys([query.name, *query.result_mappings.keys()])),
                    db_queries=(query,),
                    raw={"parent": node_id, "source": f"{stage}_db", "query": query.name, **loop_tag},
                )

            def tool_node(call: Dict[str, Any], stage: str, inputs: Tuple[str, ...]) -> Node:
                kind = call.get("kind", "http")
                fields = {k: v for k, v in call.items() if k not in ("name", "kind", "post_llm", "inputs")}
                return Node(
                    id=unique_node_id(f"{node_id}__{stage}__{call['name']}"),
                    type=kind,
                    engine="http" if kind == "http" else None,
                    model=None,
                    system_prompt=None,
                    inputs=tuple(call["inputs"]) if call.get("inputs") else inputs,
                    outputs=(call["name"],),
                    db_queries=tuple(),
                    raw={**fields, "parent": node_id, "source": f"{stage}_tool", **loop_tag},
                )

            for query in pre_queries:
                add_pre(db_node(query, "pre", node.inputs))
            for call in pre_calls:
                add_pre(tool_node(call, "pre", node.inputs))
            for query in post_queries:
                add_post(db_node(query, "post", node.inputs + node.outputs))
            for call in post_calls:
                add_post(tool_node(call, "post", tuple(dict.fromkeys(node.outputs + node.inputs))))

        return new_nodes, new_edges


_REFERENCE_PATTERN = re.compile(r"\{\{(.*?)\}\}", re.S)
_SIMPLE_PATH = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")


def _context_roots(value: Any, roots: List[str]) -> bool:
    """Collect the context keys a templated value reads; False if one is not a plain path."""
    if isinstance(value, str):
        for match in _REFERENCE_PATTERN.finditer(value):
            path = match.group(1).strip()
            if not _SIMPLE_PATH.fullmatch(path):
                return False
            roots.append(path.split(".", 1)[0])
        return "{{" not in _REFERENCE_PATTERN.sub("", value)
    if isinstance(value, dict):
        return all(_context_roots(item, roots) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_context_roots(item, roots) for item in value)
    return True


def _orders_database_state(node: Node) -> bool:
    """Whether the node has a SQL statement that is a write or not coalescible (volatile
    functions, or declared ``coalesce: false``): a read must not be moved across it."""
    from .executor import sql_coalescible  # local import: executor pulls in the engines

    return any(not (query.coalesce and sql_coalescible(query.sql)) for query in node.db_queries)


def refine_embedded_sql_dependencies(
    graph: GraphSpec,
    report: List[Dict[str, Any]] | None = None,
) -> GraphSpec:
    """Rewire pre-LLM SQL nodes to depend only on the producers of the keys they read.

    ``_expand_embedded_calls`` makes every pre-LLM statement wait for all parents of
    its LLM node. A read-only, coalescible statement whose parameters (and
    ``required_inputs``) reference only context keys that are each produced by
    exactly one non-LLM node (an input node, a processor, a tool), every producer
    being an ancestor of the statement in the unrefined graph, instead depends on
    those producers. Batch snapshot semantics (read-only data during a batch) make
    the result the same when it runs earlier, except across a SQL write or a
    non-coalescible statement: a statement that would stop waiting for an ancestor
    containing one keeps its edges. Any other node, and any statement
    that is not provably of this form, keeps its edges; so does the whole graph if
    the rewiring would create a cycle. The DB node still feeds its LLM node.

    This changes only when the statement may start, so apply it for Halo's own
    scheduler. OpWise, the serial processor and the baselines parse the unrefined
    graph. ``report`` receives one entry per rewired node (old/new predecessors).
    """
    from .executor import sql_coalescible  # local import: executor pulls in the engines

    producers: Dict[str, List[str]] = {}
    for node in graph.nodes.values():
        for key in node.outputs:
            producers.setdefault(key, []).append(node.id)
    preds: Dict[str, List[str]] = {}
    for edge in graph.edges:
        preds.setdefault(edge.target, []).append(edge.source)

    def ancestors(node_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(preds.get(node_id, ()))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(preds.get(current, ()))
        return seen

    rewired: Dict[str, Tuple[List[str], tuple]] = {}
    for node in graph.nodes.values():
        raw = node.raw if isinstance(node.raw, dict) else {}
        if node.engine != "db" or raw.get("source") != "pre_db" or len(node.db_queries) != 1:
            continue
        loop = raw.get(LOOP_KEY)
        if isinstance(loop, dict) and int(loop.get("iter", 0)) >= 1:
            continue  # its control edge from the previous round's exit test is not a data dependency
        query = node.db_queries[0]
        if query.post_llm or not (query.coalesce and sql_coalescible(query.sql)):
            continue
        parent = raw.get("parent")
        if parent not in graph.nodes or not any(e.source == node.id and e.target == parent for e in graph.edges):
            continue
        roots: List[str] = []
        if not _context_roots(query.parameters, roots):
            continue
        roots.extend(str(r).strip().split(".", 1)[0] for r in query.required_inputs)
        if not roots:
            continue
        old_preds = list(dict.fromkeys(preds.get(node.id, ())))
        reachable = ancestors(node.id)
        new_preds: List[str] = []
        ok = True
        for root in dict.fromkeys(roots):
            owners = [p for p in producers.get(root, ()) if p != node.id]
            if len(owners) != 1 or owners[0] not in reachable or is_llm_engine(graph.nodes[owners[0]].engine):
                ok = False
                break
            new_preds.append(owners[0])
        if not ok:
            continue
        new_preds = list(dict.fromkeys(new_preds))
        if set(new_preds) == set(old_preds):
            continue
        # The statement stops waiting for every ancestor that is not also an ancestor of
        # (or itself) a new predecessor. It must not move above one that writes to the
        # database or whose result may depend on when it runs.
        still_waited = set(new_preds)
        for pred in new_preds:
            still_waited |= ancestors(pred)
        if any(_orders_database_state(graph.nodes[a]) for a in reachable - still_waited):
            continue
        kept_inputs = tuple(k for k in node.inputs if k in set(roots))
        rewired[node.id] = (new_preds, kept_inputs)

    if not rewired:
        return graph

    new_edges: List[Edge] = [edge for edge in graph.edges if edge.target not in rewired]
    for node_id, (new_preds, _) in rewired.items():
        for source in new_preds:
            new_edges.append(Edge(source=source, target=node_id))

    # Acyclicity (Kahn); fall back to the unrefined graph if the rewiring would break it.
    indegree = {nid: 0 for nid in graph.nodes}
    children: Dict[str, List[str]] = {}
    for edge in new_edges:
        indegree[edge.target] += 1
        children.setdefault(edge.source, []).append(edge.target)
    frontier = [nid for nid, deg in indegree.items() if deg == 0]
    visited = 0
    while frontier:
        current = frontier.pop()
        visited += 1
        for child in children.get(current, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                frontier.append(child)
    if visited != len(indegree):
        return graph

    new_nodes = dict(graph.nodes)
    for node_id, (new_preds, kept_inputs) in rewired.items():
        new_nodes[node_id] = replace(graph.nodes[node_id], inputs=kept_inputs)
        if report is not None:
            report.append({"node": node_id, "old": list(dict.fromkeys(preds.get(node_id, ()))), "new": new_preds})
    return GraphSpec(name=graph.name, description=graph.description, nodes=new_nodes, edges=tuple(new_edges))
