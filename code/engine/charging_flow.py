"""Numerical recovery for NetworkX's empty-relabel preflow-push failure.

Successful calls retain the existing algorithm and allocation exactly. The
fallback solves the same capacitated graph; it does not round capacities or
discard a realization. No model parameters or random draws are changed.
"""

import json
import math
from pathlib import Path
import uuid

import networkx as nx

_RECOVERIES = 0


def verify_flow(graph, source, sink, value, flows):
    """Check capacity, conservation and a residual min-cut certificate."""
    capacities = [float(d["capacity"]) for _, _, d in graph.edges(data=True)]
    if any(not math.isfinite(c) or c < 0 for c in capacities):
        raise ValueError("Charging capacities must be finite and nonnegative")
    tolerance = 1e-7 + 1e-10 * max(capacities, default=0.)
    if not math.isfinite(value) or value < -tolerance:
        raise ValueError("Invalid charging maximum-flow value")
    incoming, outgoing = {n: [] for n in graph}, {n: [] for n in graph}
    residual = nx.DiGraph()
    residual.add_nodes_from(graph)
    for u, destinations in flows.items():
        for v, flow in destinations.items():
            if not math.isfinite(flow) or flow < -tolerance:
                raise ValueError("Invalid charging edge flow")
            if not graph.has_edge(u, v) and abs(flow) > tolerance:
                raise ValueError("Charging flow uses a nonexistent edge")
    for u, v, data in graph.edges(data=True):
        flow = float(flows.get(u, {}).get(v, 0.))
        capacity = float(data["capacity"])
        if flow > capacity + tolerance:
            raise ValueError("Charging edge capacity exceeded")
        outgoing[u].append(flow)
        incoming[v].append(flow)
        if capacity - flow > tolerance:
            residual.add_edge(u, v)
        if flow > tolerance:
            residual.add_edge(v, u)
    for node in graph:
        net = math.fsum(outgoing[node]) - math.fsum(incoming[node])
        expected = value if node == source else -value if node == sink else 0.
        if abs(net - expected) > tolerance * max(1, graph.degree(node)):
            raise ValueError("Charging flow violates node conservation")
    reachable = {source} | nx.descendants(residual, source)
    if sink in reachable:
        raise ValueError("Charging flow has a remaining augmenting path")
    cut = math.fsum(float(d["capacity"]) for u, v, d in graph.edges(data=True)
                    if u in reachable and v not in reachable)
    if abs(cut - value) > tolerance * max(1, graph.number_of_edges()):
        raise ValueError("Charging max-flow/min-cut certificate failed")


def charging_maximum_flow(graph, source, sink):
    global _RECOVERIES
    try:
        return nx.maximum_flow(graph, source, sink)
    except (ValueError, StopIteration) as original:
        # Do not conceal malformed-input ValueErrors or unrelated exceptions.
        if isinstance(original, ValueError) and str(original) not in {
            "min() arg is an empty sequence", "min() iterable argument is empty"
        }:
            raise
        try:
            result = nx.maximum_flow(graph, source, sink, flow_func=nx.algorithms.flow.edmonds_karp)
            verify_flow(graph, source, sink, *result)
        except Exception as fallback:
            directory = Path("solver_failure_cases")
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"charging_flow_{uuid.uuid4().hex}.json"
            path.write_text(json.dumps({"networkx_version": nx.__version__,
                "source": source, "sink": sink, "nodes": list(graph),
                "edges": [[u, v, float(d["capacity"])] for u, v, d in graph.edges(data=True)],
                "primary_error": repr(original), "fallback_error": repr(fallback)}, indent=2), encoding="utf-8")
            raise RuntimeError(f"Charging max-flow recovery failed; graph saved to {path.resolve()}") from fallback
        _RECOVERIES += 1
        if _RECOVERIES == 1 or _RECOVERIES % 100 == 0:
            print(f"[charging-flow recovery] preflow_push empty relabel; Edmonds-Karp "
                  f"capacity/conservation/min-cut checks passed. Recoveries={_RECOVERIES}", flush=True)
        return result
