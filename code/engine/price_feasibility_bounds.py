"""Optimistic hourly flow bounds, not an implementable storage or pricing policy."""
import calendar
import numpy as np

import stage1_evidence_bn_learning as stage
from scenario_v12 import hourly_inputs
from summer_bound_models import LinearModel


def certified_objective_upper(model, result, cost):
    """Lagrangian upper bound on -min(cost*x), with finite box residual correction."""
    from scipy.sparse import vstack
    a = model.matrix()
    lo, hi = np.asarray(model.lower), np.asarray(model.upper)
    eq = np.isfinite(lo) & np.isfinite(hi) & (lo == hi)
    up, low = np.isfinite(hi) & ~eq, np.isfinite(lo) & ~eq
    aub = vstack([a[up], -a[low]], format='csr')
    b = np.r_[hi[up], -lo[low]]
    # Negative multipliers for <= constraints give a valid minimization bound.
    y = np.minimum(0., np.asarray(result.ineqlin.marginals))
    z = np.asarray(result.eqlin.marginals)
    residual = cost - aub.T@y - a[eq].T@z
    lb, ub = np.asarray(model.lb), np.asarray(model.ub)
    if not np.isfinite(ub).all():
        raise ValueError('Finite bounds required for a conservative dual residual correction')
    lower_objective = float(b@y + lo[eq]@z + np.minimum(residual*lb, residual*ub).sum())
    return max(-float(result.fun), -lower_objective)+1e-7


def replay_frame(case, row, detail, month):
    hours = calendar.monthrange(2025, month)[1]*24
    gn, pn = case['gas_network'].copy(), case['power_network'].copy()
    gn['capacity'] /= hours
    pn['capacity'] /= hours
    gd = {u: v[month]/hours for u, v in case['gas_demands'].items()}
    pd = {u: v[month]/hours for u, v in case['power_demands'].items()}
    gn, pn, gd, pd = hourly_inputs(case, gn, pn, gd, pd, month, int(row['hour_in_episode']) % 24)
    components = {}
    for prefix, nodes, kind, matrix in [
        ('CMP', case['compressor_nodes'], 'compressor', stage.DEFAULT_COMPRESSOR_TRANSITION),
        ('GEN', case['generator_nodes'], 'generator', stage.DEFAULT_GENERATOR_TRANSITION)]:
        components[prefix] = {n: stage.MarkovComponent(f'{prefix}_{n}', kind, n, matrix,
            list(stage.STATE_NAMES).index(row[f'{prefix}_{n}'])) for n in nodes}
    factor = case.get('exogenous_node_failure_capacity_factor', .4)
    gg = stage.build_networkx_graph(gn, components['CMP'], 'gas_compressor',
        failed_nodes=[n for n in case.get('gas_failure_nodes', []) if row[f'GNODE_{n}'] == 'failed'], failed_node_capacity_factor=factor)
    pg = stage.build_networkx_graph(pn, components['GEN'], 'power_generator',
        failed_nodes=[n for n in case.get('power_failure_nodes', []) if row[f'PBUS_{n}'] == 'failed'], failed_node_capacity_factor=factor)
    for r in detail[detail.resource_type.isin(['wind', 'solar'])].itertuples():
        pg[0][int(r.power_bus)]['capacity'] = float(r.final_source_capacity_MWh)
    for c in case['gas_to_power_couplings']:
        r = detail[detail.resource_type.eq('gas_generation') & detail.power_bus.eq(c['power_bus'])].iloc[0]
        if not np.isclose(pg[0][c['power_bus']]['capacity'], r.final_source_capacity_MWh, atol=1e-7):
            raise ValueError('Generator replay mismatch')
    for domain, demands, prefix in [('gas', gd, 'GUSER_'), ('power', pd, 'PUSER_')]:
        fuel = {c['gas_user'] for c in case['gas_to_power_couplings']}
        for u, d in demands.items():
            if domain == 'gas' and u in fuel:
                continue
            if not np.isclose(d, row[f'PHYS__demand__{prefix}{u}'], atol=1e-6, rtol=0):
                raise ValueError('Demand replay mismatch')
    return dict(gg=gg, pg=pg, gd=gd, pd=pd,
        gs=stage.infer_sink_node(case['gas_network'], sorted(gd)),
        ps=stage.infer_sink_node(case['power_network'], sorted(pd)),
        couplings=case['gas_to_power_couplings'], storage=case['storage_configs'])


def optimistic_event_bounds(frame, gas_multipliers, power_multipliers):
    """Fixed capacities; free hourly H2 energy at its rated power is an UPPER bound.

    Each marginal objective may choose a different allocation. Other service
    targets, hourly dispatch priorities, and cross-time SOC constraints are
    omitted only to enlarge the feasible set; passing never proves feasibility.
    """
    m = LinearModel()
    fuel = {c['gas_user'] for c in frame['couplings']}
    graphs = {'gas': frame['gg'].copy(), 'power': frame['pg'].copy()}
    sinks = {'gas': frame['gs'], 'power': frame['ps']}
    demands = {'gas': {u: d*(1. if u in fuel else gas_multipliers[u]) for u, d in frame['gd'].items()},
               'power': {u: d*power_multipliers[u] for u, d in frame['pd'].items()}}
    for d in graphs:
        for u, demand in demands[d].items():
            if not np.isfinite(demand) or demand <= 0:
                raise ValueError('Positive finite bound demands required')
            graphs[d].add_edge(u, sinks[d], capacity=demand)
    for node, config in frame['storage'].items():
        graphs['power'].add_edge(0, node, capacity=config['power_capacity_MW'])
    edges = {}
    for domain, graph in graphs.items():
        for u, v, data in graph.edges(data=True):
            edges[domain, u, v] = m.var((domain, u, v), 0., float(data['capacity']))
        for node in graph:
            if node not in (0, sinks[domain]):
                m.row({idx: float(v == node)-float(u == node) for (d, u, v), idx in edges.items()
                       if d == domain and (u == node or v == node)}, 0., 0.)
    for c in frame['couplings']:
        m.row({edges['gas', c['gas_user'], frame['gs']]: 1.,
               edges['power', 0, c['power_bus']]: -c['coefficient']}, 0., 0.)
    terminal = {'gas': {u: d for u, d in demands['gas'].items() if u not in fuel}, 'power': demands['power']}
    alpha = m.var('joint_mean_ratio', 0., 1.)
    vectors = {}
    for domain in graphs:
        row = {edges[domain, u, sinks[domain]]: 1/(len(terminal[domain])*d) for u, d in terminal[domain].items()}
        m.row({alpha: 1., **{i: -v for i, v in row.items()}}, high=0.)
        vectors[domain.upper()+'_SYSTEM'] = row
    vectors['IES_SYSTEM'] = {alpha: 1.}
    # Individual bounds expose impossible protected users even if means look good.
    for domain, prefix in [('gas', 'GUSER_'), ('power', 'PUSER_')]:
        for u, d in terminal[domain].items():
            vectors[prefix+str(u)] = {edges[domain, u, sinks[domain]]: 1/d}
    bounds, errors = {}, []
    for node, vector in vectors.items():
        cost = np.zeros(len(m.keys))
        for i, value in vector.items():
            cost[i] = -value
        result = m.lp(cost)
        bounds[node] = min(1., max(0., certified_objective_upper(m, result, cost)))
        errors.append(m.check(result.x))
    return bounds, max(errors)
