"""Conserving gas/electric generalized maximum flow, solved with SciPy HiGHS."""

import numpy as np
import networkx as nx
from solver_options import linprog
from pathlib import Path
import json
import uuid

_RECOVERY_COUNT = 0


class _NumericalFailure(RuntimeError):
    pass


def _checked_lp(objective, equations, constraints, rhs, bounds, method, options, scaled):
    a = np.asarray(constraints, dtype=float) if len(constraints) else None
    b = np.asarray(rhs, dtype=float) if len(constraints) else None
    eq = equations if equations is not None and len(equations) else None
    if scaled:
        a_scale = np.maximum(np.max(np.abs(a), axis=1), 1e-12) if a is not None else None
        eq_scale = np.maximum(np.max(np.abs(eq), axis=1), 1e-12) if eq is not None else None
    else:
        a_scale = np.ones(len(a)) if a is not None else None
        eq_scale = np.ones(len(eq)) if eq is not None else None
    try:
        result = linprog(objective, A_ub=None if a is None else a/a_scale[:, None],
                         b_ub=None if b is None else b/a_scale,
                         A_eq=None if eq is None else eq/eq_scale[:, None],
                         b_eq=None if eq is None else np.zeros(len(eq)),
                         bounds=bounds, method=method, options=options)
    except AttributeError as exc:
        # Retry this observed SciPy/HiGHS result-extraction failure on the same LP.
        if 'HighsBasisStatus' not in str(exc):
            raise
        raise _NumericalFailure(f'{method}: HiGHS basis extraction failed: {exc}') from exc
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        raise _NumericalFailure(f"{method}: status={result.status}; {result.message}")
    x = result.x
    lower, upper = np.asarray(bounds, dtype=float).T
    bound_error = max(float(np.max(lower-x)), float(np.max(x-upper)), 0.)
    equality_error = float(np.max(np.abs(eq @ x))) if eq is not None else 0.
    # Preserve the original solver's successful path at its original tolerance.
    # Scaled retries are checked in the units of their normalized rows.
    inequality_error = (float(np.max((a @ x-b)/a_scale)) if a is not None else 0.)
    if bound_error > 1e-7 or equality_error > 1e-6 or inequality_error > 1e-7:
        raise _NumericalFailure(f"Solver returned an invalid primal solution: bounds={bound_error}, "
                                f"conservation={equality_error}, inequality={inequality_error}, scaled={scaled}")
    return result


def _lexicographic_dispatch(equations, constraints, rhs, bounds, alpha, utility, cost, secondary_cost=None):
    global _RECOVERY_COUNT
    strict = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9,
              "ipm_optimality_tolerance": 1e-10}
    attempts = [("highs", None, False),
                ("highs-ds", {**strict, "presolve": True}, True),
                ("highs-ds", {**strict, "presolve": False}, True),
                ("highs-ipm", {**strict, "presolve": False}, True)]
    failures = []
    for attempt, (method, options, scaled) in enumerate(attempts):
        rows, limits = list(constraints), list(rhs)
        stage = "priority_service"
        try:
            objective = np.zeros(len(bounds))
            objective[alpha] = -1.
            first = _checked_lp(objective, equations, rows, limits, bounds, method, options, scaled)
            lock = np.zeros(len(bounds))
            lock[alpha] = -1.
            rows.append(lock)
            limits.append(-max(0., first.x[alpha]-1e-8))
            stage = "total_service"
            second = _checked_lp(utility, equations, rows, limits, bounds, method, options, scaled)
            rows.append(utility)
            limits.append(float(utility @ second.x)+1e-8)
            stage = "thermal_cost"
            result = _checked_lp(cost, equations, rows, limits, bounds, method, options, scaled)
            if secondary_cost is not None:
                rows.append(cost)
                limits.append(float(cost @ result.x)+1e-8)
                stage = "thermal_cost_after_minimum_storage"
                result = _checked_lp(secondary_cost, equations, rows, limits, bounds, method, options, scaled)
            result["numerical_retry_count"] = attempt
            if attempt:
                _RECOVERY_COUNT += 1
                if _RECOVERY_COUNT in (1, 10, 100) or _RECOVERY_COUNT % 1000 == 0:
                    print(f"[solver recovery] Successful recoveries={_RECOVERY_COUNT}; "
                          f"method={method}, scaled={scaled}. Physical constraints and "
                          "1e-8 objective locks unchanged.", flush=True)
            return result
        except _NumericalFailure as exc:
            failures.append(f"attempt={attempt}, stage={stage}, scaled={scaled}: {exc}")
    # A failed realization is not discarded, replaced by zero, or treated as success.
    directory = Path("solver_failure_cases")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"coupled_lp_{uuid.uuid4().hex}.npz"
    np.savez_compressed(path, equations=np.empty((0,len(bounds))) if equations is None else equations,
                        constraints=np.asarray(constraints).reshape(-1,len(bounds)), rhs=np.asarray(rhs),
                        bounds=np.asarray(bounds), alpha=np.array(alpha), utility=utility, cost=cost)
    path.with_suffix(".json").write_text(json.dumps({"failures": failures}, indent=2), encoding="utf-8")
    raise RuntimeError("Coupled flow solver exhausted numerical recovery. Reproducible LP saved to "
                       f"{path.resolve()}. " + " | ".join(failures))


def solve_dispatch(gas_graph, power_graph, gas_sink, power_sink,
                   gas_demands, power_demands, couplings=(), gas_priorities=None,
                   power_priorities=None, thermal_nodes=(), storage_source_nodes=(),
                   gas_service_floors=None, fuel_nominations=None, fuel_balancing_limits=None,
                   minimize_storage_first=False):
    graphs = {"gas": gas_graph.copy(), "power": power_graph.copy()}
    sinks = {"gas": gas_sink, "power": power_sink}
    demands = {"gas": gas_demands, "power": power_demands}
    priorities = {"gas": gas_priorities or {}, "power": power_priorities or {}}
    for domain, graph in graphs.items():
        for user, demand in demands[domain].items():
            graph.add_edge(user, sinks[domain], capacity=max(0., float(demand)))
    edges = [(domain, u, v) for domain, graph in graphs.items() for u, v in graph.edges]
    ix = {edge: i for i, edge in enumerate(edges)}
    alpha = len(edges)
    nominations = fuel_nominations or {}
    balancing_limits = fuel_balancing_limits or {}
    if set(balancing_limits) - set(nominations):
        raise ValueError("Balancing limits require corresponding fuel nominations")
    if any(not np.isfinite(v) or v < 0 for v in balancing_limits.values()):
        raise ValueError("Balancing limits must be finite and nonnegative")
    recourse_ix = {user: alpha + 1 + i for i, user in enumerate(sorted(nominations))}
    nv = alpha + 1 + len(recourse_ix)
    bounds = ([(0., float(graphs[d][u][v]["capacity"])) for d, u, v in edges] + [(0., 1.)]
              + [(0., min(max(0., float(gas_demands[user])),
                          float(balancing_limits.get(user, gas_demands[user]))))
                 for user in sorted(nominations)])
    for user, floor in (gas_service_floors or {}).items():
        idx = ix["gas", user, gas_sink]
        bounds[idx] = (max(0., float(floor)), bounds[idx][1])
    if not np.isfinite(np.asarray(bounds)).all() or any(hi < lo for lo, hi in bounds):
        raise ValueError("Network capacities must be finite and nonnegative")
    equations = []
    for domain, graph in graphs.items():
        for node in graph:
            if node in (0, sinks[domain]):
                continue
            row = np.zeros(nv)
            for d, u, v in edges:
                if d == domain:
                    row[ix[d, u, v]] = float(v == node) - float(u == node)
            equations.append(row)
    conversion_users = set()
    seen_buses = set()
    for coupling in couplings:
        user, bus, coefficient = coupling["gas_user"], coupling["power_bus"], coupling["coefficient"]
        if coefficient <= 0 or user in conversion_users or bus in seen_buses:
            raise ValueError("V10 requires positive coefficients and one gas-user/plant mapping per bus")
        conversion_users.add(user)
        seen_buses.add(bus)
        row = np.zeros(nv)
        row[ix["gas", user, gas_sink]] = 1.
        row[ix["power", 0, bus]] = -coefficient
        equations.append(row)
    constraints, rhs = [], []
    # Real-time fuel above a nomination is allowed, but never above the contract.
    # Its premium is a benchmark cost at fixed service, not fabricated gas supply.
    for user, idx in recourse_ix.items():
        row = np.zeros(nv)
        row[ix["gas", user, gas_sink]], row[idx] = 1., -1.
        constraints.append(row)
        rhs.append(max(0., float(nominations[user])))
    utility = np.zeros(nv)
    for domain in graphs:
        terminal_users = {u: d for u, d in demands[domain].items()
                          if d > 0 and not (domain == "gas" and u in conversion_users)}
        for user, demand in terminal_users.items():
            idx = ix[domain, user, sinks[domain]]
            priority = float(np.clip(priorities[domain].get(user, 1.), .1, 1.))
            row = np.zeros(nv)
            row[alpha], row[idx] = demand * priority, -1.
            constraints.append(row)
            rhs.append(0.)
            utility[idx] = -priority / (max(len(terminal_users), 1) * demand)
    eq = np.array(equations) if equations else None

    # Minimize actual thermal production at fixed service before charging H2.
    cost = np.zeros(nv)
    for coupling in couplings:
        if coupling["gas_user"] in recourse_ix:
            cost[recourse_ix[coupling["gas_user"]]] = 0.25 / coupling["coefficient"]
    for i, (domain, u, v) in enumerate(edges):
        cost[i] = 1e-7
        if domain == "power" and u == 0 and v in set(storage_source_nodes):
            cost[i] = .01
        if domain == "power" and u == 0 and v in (seen_buses | set(thermal_nodes)):
            cost[i] = 1.
    storage_cost = np.zeros(nv)
    for i, (domain, u, v) in enumerate(edges):
        if domain == "power" and u == 0 and v in set(storage_source_nodes):
            storage_cost[i] = 1.
    result = (_lexicographic_dispatch(eq, constraints, rhs, bounds, alpha, utility, storage_cost, cost)
              if minimize_storage_first else
              _lexicographic_dispatch(eq, constraints, rhs, bounds, alpha, utility, cost))
    flows = {d: {} for d in graphs}
    for i, (domain, u, v) in enumerate(edges):
        flows[domain][u, v] = max(0., float(result.x[i]))
    balance_error = float(np.max(np.abs(eq @ result.x))) if equations else 0.
    fuel_error = max((abs(flows["gas"][c["gas_user"], gas_sink]
                          - c["coefficient"] * flows["power"][0, c["power_bus"]])
                      for c in couplings), default=0.)
    return {"flows": flows, "gas_served": {u: flows["gas"].get((u, gas_sink), 0.) for u in gas_demands},
            "power_served": {u: flows["power"].get((u, power_sink), 0.) for u in power_demands},
            "balance_error": balance_error, "fuel_error": fuel_error,
            "fuel_recourse": {u: max(0., flows["gas"].get((u, gas_sink), 0.) - nominations[u])
                              for u in nominations},
            "numerical_retry_count": int(result["numerical_retry_count"])}


def fuel_deliverability(gas_graph, gas_sink, terminal_delivery, plant_requests):
    """Simultaneous fuel capability, keeping actual terminal gas service fixed.

    This is a counterfactual gas-only test, not additional physical consumption.
    Economic redispatch between plants must not be labelled a fuel outage.
    """
    demands = {**terminal_delivery, **plant_requests}
    probe = solve_dispatch(gas_graph, nx.DiGraph(), gas_sink, -1000, demands, {},
                           gas_service_floors=terminal_delivery)
    return {user: probe["gas_served"][user] for user in plant_requests}


def dispatch_with_storage(gas_graph, power_graph, gas_sink, power_sink, gas_demands,
                          power_demands, couplings, renewable_nodes, storage_configs,
                          soc, gas_priorities=None, power_priorities=None, dt=1., enabled=True,
                          allow_discharge=True, fuel_nominations=None, fuel_balancing_limits=None):
    graph = power_graph.copy()
    for node in storage_configs:
        graph.add_edge(0, node, capacity=0.)
    kwargs = dict(gas_graph=gas_graph, gas_sink=gas_sink, power_sink=power_sink,
                  gas_demands=gas_demands, power_demands=power_demands, couplings=couplings,
                  gas_priorities=gas_priorities, power_priorities=power_priorities,
                  storage_source_nodes=tuple(storage_configs), fuel_nominations=fuel_nominations,
                  fuel_balancing_limits=fuel_balancing_limits)
    result = solve_dispatch(power_graph=graph, **kwargs)
    deficit = max(0., sum(power_demands.values()) - sum(result["power_served"].values()))
    from scenario_v12 import supply_tolerance
    deficit_tolerance = supply_tolerance(sum(power_demands.values()))
    # Retain stored hydrogen when it would only displace thermal generation.
    if enabled and allow_discharge and deficit > deficit_tolerance:
        for node, config in storage_configs.items():
            floor = config["min_soc_ratio"] * config["energy_capacity_MWh"]
            graph[0][node]["capacity"] = min(deficit / max(len(storage_configs), 1), config["power_capacity_MW"] * dt,
                max(0., soc[node] - floor) * config["discharge_efficiency"])
        result = solve_dispatch(power_graph=graph, **kwargs)
    output = {node: result["flows"]["power"].get((0, node), 0.) for node in storage_configs}
    charge = {node: 0. for node in storage_configs}
    charge_flows = {}
    # Charge only from unused renewable energy deliverable through residual lines.
    if enabled and sum(output.values()) <= 1e-7:
        residual = nx.DiGraph()
        charging_sink = "h2_charge_sink"
        for u, v, data in graph.edges(data=True):
            if v == power_sink or u == power_sink or (u == 0 and v not in renewable_nodes):
                continue
            cap = max(0., data["capacity"] - result["flows"]["power"].get((u, v), 0.))
            residual.add_edge(u, v, capacity=cap)
        for node, config in storage_configs.items():
            room = max(0., config["energy_capacity_MWh"] - soc[node])
            residual.add_edge(node, charging_sink, capacity=min(config["power_capacity_MW"] * dt,
                                                               room / config["charge_efficiency"]))
        if 0 in residual and charging_sink in residual:
            from charging_flow import charging_maximum_flow
            _, charge_flows = charging_maximum_flow(residual, 0, charging_sink)
            charge = {node: charge_flows.get(node, {}).get(charging_sink, 0.) for node in storage_configs}
    storage = {}
    for node, config in storage_configs.items():
        before = soc[node]
        added = charge[node] * config["charge_efficiency"]
        withdrawn = output[node] / config["discharge_efficiency"]
        after = before + added - withdrawn
        floor, ceiling = config["min_soc_ratio"] * config["energy_capacity_MWh"], config["energy_capacity_MWh"]
        if not floor - 1e-6 <= after <= ceiling + 1e-6:
            raise RuntimeError("Storage energy constraint violated")
        soc[node] = after
        storage[node] = dict(soc_before_MWh=before, soc_after_MWh=after,
                             deficit_tolerance_MWh=deficit_tolerance,
                             power_deficit_before_storage_MWh=deficit,
                             charge_input_MWh=charge[node], charge_MWh=added,
                             discharge_MWh=withdrawn, dispatch_to_grid_MWh=output[node],
                             storage_balance_error_MWh=after-before-added+withdrawn,
                             actual_generation_MWh=output[node], soc_ratio_after=after/ceiling,
                             state="charge" if charge[node] > 1e-7 else "discharge" if output[node] > 1e-7 else "standby")
    result["storage"] = storage
    result["renewable_charge"] = {n: charge_flows.get(0, {}).get(n, 0.) for n in renewable_nodes}
    return result
