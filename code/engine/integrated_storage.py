"""Causal gas-and-power-aware hydrogen support; no forecast or free initial SOC."""
import networkx as nx
from dispatch_engine import solve_dispatch


def dispatch_with_storage(gas_graph, power_graph, gas_sink, power_sink, gas_demands,
                          power_demands, couplings, renewable_nodes, storage_configs,
                          soc, gas_priorities=None, power_priorities=None, dt=1., enabled=True,
                          allow_discharge=True, fuel_nominations=None, fuel_balancing_limits=None,
                          storage_policy='adequacy'):
    if storage_policy not in ('adequacy','renewable_buffer'):
        raise ValueError('Unknown causal H2 operating rule')
    graph = power_graph.copy()
    for node in storage_configs: graph.add_edge(0,node,capacity=0.)
    kwargs = dict(gas_graph=gas_graph,gas_sink=gas_sink,power_sink=power_sink,
                  gas_demands=gas_demands,power_demands=power_demands,couplings=couplings,
                  gas_priorities=gas_priorities,power_priorities=power_priorities,
                  storage_source_nodes=tuple(storage_configs),fuel_nominations=fuel_nominations,
                  fuel_balancing_limits=fuel_balancing_limits)
    result = solve_dispatch(power_graph=graph,**kwargs)
    fuel = {c['gas_user'] for c in couplings}
    terminal = {u:d for u,d in gas_demands.items() if u not in fuel}
    power_deficit = max(0.,sum(power_demands.values())-sum(result['power_served'].values()))
    gas_deficit = sum(max(0.,d-result['gas_served'][u]) for u,d in terminal.items())
    from scenario_v12 import supply_tolerance
    tolerance = supply_tolerance(sum(power_demands.values()))
    gas_tolerance = supply_tolerance(sum(terminal.values()))
    usable = sum(max(0.,soc[n]-c['min_soc_ratio']*c['energy_capacity_MWh'])*c['discharge_efficiency']
                 for n,c in storage_configs.items())
    renewable_deficit = max(0.,sum(power_demands.values())-sum(
        graph[0][n]['capacity'] for n in renewable_nodes if graph.has_edge(0,n)))
    buffer_request = storage_policy=='renewable_buffer' and renewable_deficit>tolerance
    triggered = bool(enabled and allow_discharge and usable>tolerance and
                     (buffer_request or power_deficit>tolerance or gas_deficit>gas_tolerance))
    if triggered:
        for node, config in storage_configs.items():
            floor = config['min_soc_ratio']*config['energy_capacity_MWh']
            graph[0][node]['capacity'] = min(config['power_capacity_MW']*dt,
                max(0.,soc[node]-floor)*config['discharge_efficiency'])
        result = solve_dispatch(power_graph=graph,minimize_storage_first=not buffer_request,**kwargs)
    output = {n:result['flows']['power'].get((0,n),0.) for n in storage_configs}
    charge = {n:0. for n in storage_configs}; charge_flows = {}
    if enabled and sum(output.values())<=1e-7:
        residual = nx.DiGraph(); charging_sink='h2_charge_sink'
        for u,v,data in graph.edges(data=True):
            if v==power_sink or u==power_sink or (u==0 and v not in renewable_nodes):continue
            cap=max(0.,data['capacity']-result['flows']['power'].get((u,v),0.))
            residual.add_edge(u,v,capacity=cap)
        for node,config in storage_configs.items():
            room=max(0.,config['energy_capacity_MWh']-soc[node])
            residual.add_edge(node,charging_sink,capacity=min(config['power_capacity_MW']*dt,
                room/config['charge_efficiency']))
        if 0 in residual and charging_sink in residual:
            from charging_flow import charging_maximum_flow
            _,charge_flows=charging_maximum_flow(residual,0,charging_sink)
            charge={n:charge_flows.get(n,{}).get(charging_sink,0.) for n in storage_configs}
    storage={}
    for node,config in storage_configs.items():
        before=soc[node]; added=charge[node]*config['charge_efficiency']
        withdrawn=output[node]/config['discharge_efficiency']; after=before+added-withdrawn
        floor=config['min_soc_ratio']*config['energy_capacity_MWh']; ceiling=config['energy_capacity_MWh']
        if not floor-1e-6<=after<=ceiling+1e-6:raise RuntimeError('Storage energy constraint violated')
        if charge[node]>1e-7 and output[node]>1e-7:raise RuntimeError('Simultaneous H2 charge/discharge')
        soc[node]=after
        storage[node]=dict(soc_before_MWh=before,soc_after_MWh=after,
            deficit_tolerance_MWh=tolerance,power_deficit_before_storage_MWh=power_deficit,
            gas_terminal_deficit_before_storage_1000m3=gas_deficit,
            integrated_support_triggered=triggered,low_renewable_discharge_allowed=bool(allow_discharge),
            storage_policy=storage_policy,renewable_deficit_before_storage_MWh=renewable_deficit,
            charge_input_MWh=charge[node],charge_MWh=added,discharge_MWh=withdrawn,
            dispatch_to_grid_MWh=output[node],storage_balance_error_MWh=after-before-added+withdrawn,
            actual_generation_MWh=output[node],soc_ratio_after=after/ceiling,
            state='charge' if charge[node]>1e-7 else 'discharge' if output[node]>1e-7 else 'standby')
    result['storage']=storage
    result['renewable_charge']={n:charge_flows.get(0,{}).get(n,0.) for n in renewable_nodes}
    return result
