"""Conditional, no-harm service redispatch with a fixed chronological H2 schedule.

The charge commodity can start only at renewables and shares line capacities with
service flows. No energy-unconstrained storage or independent-user witnesses are
used as a jointly feasible operating solution.
"""
import copy
import numpy as np
from summer_bound_models import LinearModel
from price_feasibility_bounds import certified_objective_upper

THRESHOLD = .98
WITNESS_TARGET = .98001


def build(frame, reference, storage, renewables):
    m = LinearModel()
    graphs = {'gas': frame['gg'].copy(), 'power': frame['pg'].copy()}
    demands = {'gas': frame['gd'], 'power': frame['pd']}
    sinks = {'gas': frame['gs'], 'power': frame['ps']}
    fuel = {c['gas_user'] for c in frame['couplings']}
    for domain, graph in graphs.items():
        for u, demand in demands[domain].items():
            graph.add_edge(u, sinks[domain], capacity=float(demand))
    for u, record in storage.items():
        graphs['power'].add_edge(0, u, capacity=float(record['dispatch_to_grid_MWh']))
    edges, terminal, vectors, charge = {}, {}, {}, {}
    for domain, graph in graphs.items():
        for u, v, data in graph.edges(data=True):
            cap = float(data['capacity'])
            if not np.isfinite(cap) or cap < 0:
                raise ValueError('Invalid physical capacity')
            low = cap if domain == 'power' and u == 0 and v in storage else 0.
            if v == sinks[domain] and u in demands[domain] and not (domain == 'gas' and u in fuel):
                node = ('GUSER_' if domain == 'gas' else 'PUSER_')+str(u)
                if not np.isfinite(reference[node]) or reference[node] > cap+1e-6 or reference[node] < -1e-7:
                    raise ValueError('Invalid reference delivery')
                low = min(cap, max(0., reference[node]))
                terminal[node] = (domain, u, cap)
            edges[domain, u, v] = m.var(('service', domain, u, v), low, cap)
        for u in graph:
            if u not in (0, sinks[domain]):
                m.row({i: float(v == u)-float(w == u) for (d, w, v), i in edges.items()
                       if d == domain and (w == u or v == u)}, 0., 0.)
    for c in frame['couplings']:
        m.row({edges['gas', c['gas_user'], sinks['gas']]: 1.,
               edges['power', 0, c['power_bus']]: -c['coefficient']}, 0., 0.)
    # A separate renewable-only commodity reserves the actual charging input.
    for u, v, data in graphs['power'].edges(data=True):
        if v == sinks['power'] or u == sinks['power'] or (u == 0 and v not in renewables):
            continue
        cap = float(data['capacity'])
        charge[u, v] = m.var(('charge', u, v), 0., cap)
        m.row({edges['power', u, v]: 1., charge[u, v]: 1.}, high=cap)
    for u in graphs['power']:
        if u in (0, sinks['power']):
            continue
        required = float(storage.get(u, {}).get('charge_input_MWh', 0.))
        m.row({i: float(v == u)-float(w == u) for (w, v), i in charge.items()
               if w == u or v == u}, required, required)
    for node, (domain, u, demand) in terminal.items():
        if demand <= 0: raise ValueError('Positive terminal demands required')
        vectors[node] = {edges[domain, u, sinks[domain]]: 1./demand}
    for domain in graphs:
        users = [n for n, (d, _, _) in terminal.items() if d == domain]
        vectors[domain.upper()+'_SYSTEM'] = {
            i: v/len(users) for n in users for i, v in vectors[n].items()}
    ies = m.var('IES_SYSTEM', 0., 1.)
    for node in ('GAS_SYSTEM', 'POWER_SYSTEM'):
        m.row({ies: 1., **{i: -v for i, v in vectors[node].items()}}, high=0.)
    vectors['IES_SYSTEM'] = {ies: 1.}
    alpha = m.var('all_terminal_minimum', 0., 1.)
    for node in terminal:
        m.row({alpha: 1., **{i: -v for i, v in vectors[node].items()}}, high=0.)
    capped = {}
    for node in terminal:
        j = m.var(('capped_service', node), 0., WITNESS_TARGET)
        m.row({j: 1., **{i: -v for i, v in vectors[node].items()}}, high=0.)
        capped[node] = j
    return m, edges, charge, terminal, vectors, alpha, capped


def optimize(m, vector):
    cost = np.zeros(len(m.keys))
    for i, v in vector.items(): cost[i] = -v
    result = m.lp(cost)
    upper = certified_objective_upper(m, result, cost)
    return result, upper, m.check(result.x)


def ratios(x, vectors):
    values = {n: float(sum(x[i]*v for i, v in a.items())) for n, a in vectors.items()}
    values['IES_SYSTEM'] = min(values['GAS_SYSTEM'], values['POWER_SYSTEM'])
    return values


def solve(model):
    m, edges, charge, terminal, vectors, alpha, capped = model
    first, joint_upper, error = optimize(m, {alpha: 1.})
    bounds = {}
    if first.x[alpha] >= WITNESS_TARGET:
        bounds = {n: 1. for n in vectors}
    else:
        for node, vector in vectors.items():
            _, upper, err = optimize(m, vector)
            error = max(error, err)
            bounds[node] = min(1., upper)
    witness_model = copy.deepcopy(m)
    witness_model.row({alpha: 1.}, low=max(0., first.x[alpha]-1e-8))
    # At the optimal joint floor, fill remaining service shortfalls up to the
    # unchanged 98% criterion plus a numerical margin, rather than sacrifice users.
    result, _, err = optimize(witness_model, {i: 1. for i in capped.values()})
    values = ratios(result.x, vectors)
    if any(values[n] > bounds[n]+2e-6 for n in values):
        raise RuntimeError('Common witness exceeds a marginal upper bound')
    return result.x, values, bounds, min(1., joint_upper), max(error, err)


def check_storage(detail, configs):
    max_error = 0.
    for node, config in configs.items():
        records = detail[detail.resource_type.eq('h2_battery_storage') & detail.power_bus.eq(node)].sort_values('hour_in_episode')
        if len(records) != 72 or records.hour_in_episode.tolist() != list(range(72)):
            raise ValueError('Storage chronology incomplete')
        floor = config['min_soc_ratio']*config['energy_capacity_MWh']
        before, after = records.soc_before_MWh.to_numpy(), records.soc_after_MWh.to_numpy()
        cin, dout = records.charge_input_MWh.to_numpy(), records.dispatch_to_grid_MWh.to_numpy()
        error = max(abs(before[0]-floor), float(np.max(abs(before[1:]-after[:-1]))),
                    float(np.max(abs(after-before-cin*config['charge_efficiency']+dout/config['discharge_efficiency']))))
        if error > 1e-5 or min(before.min(), after.min()) < floor-1e-5 or max(before.max(), after.max()) > config['energy_capacity_MWh']+1e-5:
            raise ValueError('Invalid stored-energy trajectory')
        if min(cin.min(), dout.min()) < -1e-7 or max(cin.max(), dout.max()) > config['power_capacity_MW']+1e-5:
            raise ValueError('Invalid storage power')
        if np.any((cin > 1e-7) & (dout > 1e-7)):
            raise ValueError('Simultaneous charge/discharge')
        max_error = max(max_error, error)
    return max_error
