"""Causal service-deficit dispatcher shared by baseline and price policies.

Virtual deficits prioritize underserved users; they are not a feasibility proof.
The price agents do not control this fixed operational rule.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint
from solver_options import milp
from joint_model import build
import integrated_storage


def solve_service_pattern(m, cost, flags, storage_cost):
    """Certify the rounded event pattern with its continuous physical model."""
    bounds = {i:(m.lb[i],m.ub[i]) for i in flags.values()}
    failures=[]
    for retry,tolerance in enumerate((None,1e-9,1e-10)):
        for i,(low,high) in bounds.items():m.lb[i],m.ub[i]=low,high
        options=dict(time_limit=3.,mip_rel_gap=0.)
        if tolerance is not None:options['mip_feasibility_tolerance']=tolerance
        result=milp(cost,integrality=m.integrality,bounds=Bounds(m.lb,m.ub),
            constraints=LinearConstraint(m.matrix().tocsc(),m.lower,m.upper),options=options)
        try:
            if result.x is None:
                raise RuntimeError('Hourly service MILP has no incumbent: '+result.message)
            m.check(result.x,integer=True)
            for i in flags.values():m.lb[i]=m.ub[i]=float(round(result.x[i]))
            least_storage=m.lp(storage_cost)
            if retry:m.check(least_storage.x,integer=True,tolerance=1e-7)
        except RuntimeError as exc:
            failures.append(str(exc))
            continue
        if retry:
            print(f'[EVENT INTEGER RECOVERY] tolerance={tolerance}; fixed-event LP verified',flush=True)
        return result,least_storage,retry
    raise RuntimeError('No certified fixed service-event pattern after bounded MILP retries: '+repr(failures))


class EventController:
    def __init__(self, targets):
        self.targets=dict(targets);self.debt={n:0. for n in targets};self.trace=[]

    def solve(self, gas_graph, power_graph, gas_sink, power_sink, gas_demands,
              power_demands, couplings=(), gas_priorities=None, power_priorities=None,
              storage_source_nodes=(), fuel_nominations=None, fuel_balancing_limits=None,
              minimize_storage_first=False):
        frame=dict(gg=gas_graph,pg=power_graph,gs=gas_sink,ps=power_sink,
                   gd=gas_demands,pd=power_demands,couplings=couplings)
        fuel={c['gas_user'] for c in couplings}
        reference={**{'GUSER_'+str(u):0. for u in gas_demands if u not in fuel},
                   **{'PUSER_'+str(u):0. for u in power_demands}}
        # Charging is performed afterwards using only residual renewable capacity.
        model=build(frame,reference,{},set())
        m,edges,_,terminal,vectors,_,_=model
        recourse={}
        for user,nomination in (fuel_nominations or {}).items():
            limit=float((fuel_balancing_limits or {}).get(user,gas_demands[user]))
            recourse[user]=m.var(('fuel_recourse',user),0.,min(limit,gas_demands[user]))
            m.row({edges['gas',user,gas_sink]:1.,recourse[user]:-1.},high=max(0.,nomination))
        flags={}
        for node in self.targets:
            if node not in vectors:raise ValueError('Service target missing from physical model: '+node)
            flag=m.var(('event',node),0.,1.,integer=True);flags[node]=flag
            m.row({flag:.98001,**{i:-v for i,v in vectors[node].items()}},high=0.)
        cost=np.zeros(len(m.keys))
        counts={'GUSER_':sum(n.startswith('GUSER_') for n in self.targets),
                'PUSER_':sum(n.startswith('PUSER_') for n in self.targets)}
        for node,flag in flags.items():
            # Equal total terminal weight per energy domain; a network with
            # more modeled user nodes must not automatically get more priority.
            weight=next((1./count for prefix,count in counts.items() if node.startswith(prefix)),1.)
            cost[flag]=-weight*(1.+self.debt[node])/max(.01,1.-self.targets[node])
        # Reserve H2 once service events are secured. Maximizing volume first
        # would spend scarce stored energy on the last 2% instead of later events.
        storage_cost=np.zeros(len(m.keys))
        for node in storage_source_nodes:storage_cost[edges['power',0,node]]=1.
        result,least_storage,retries=solve_service_pattern(m,cost,flags,storage_cost)
        if minimize_storage_first:
            m.row({i:float(v) for i,v in enumerate(storage_cost) if v},high=float(storage_cost@least_storage.x)+1e-8)
        utility=np.zeros(len(m.keys))
        for domain in ('GAS_SYSTEM','POWER_SYSTEM'):
            for i,v in vectors[domain].items():utility[i]-=v
        served=m.lp(utility)
        m.row({i:float(v) for i,v in enumerate(utility) if v},high=float(utility@served.x)+1e-8)
        thermal=np.zeros(len(m.keys))
        for c in couplings:
            thermal[edges['power',0,c['power_bus']]]=1.
            if c['gas_user'] in recourse:thermal[recourse[c['gas_user']]]=.25/c['coefficient']
        for i in edges.values():thermal[i]+=1e-7
        final=m.lp(thermal);m.check(final.x,integer=True)
        flows={d:{} for d in ('gas','power')}
        for (d,u,v),i in edges.items():flows[d][u,v]=max(0.,float(final.x[i]))
        balance=max(abs(sum(value*(int(v==node)-int(u==node)) for (u,v),value in flows[d].items()))
            for d,graph,sink in [('gas',gas_graph,gas_sink),('power',power_graph,power_sink)]
            for node in graph if node not in (0,sink))
        fuel_error=max((abs(flows['gas'][c['gas_user'],gas_sink]-c['coefficient']*flows['power'][0,c['power_bus']]) for c in couplings),default=0.)
        return dict(flows=flows,gas_served={u:flows['gas'].get((u,gas_sink),0.) for u in gas_demands},
            power_served={u:flows['power'].get((u,power_sink),0.) for u in power_demands},
            balance_error=balance,fuel_error=fuel_error,
            fuel_recourse={u:max(0.,flows['gas'][u,gas_sink]-v) for u,v in (fuel_nominations or {}).items()},
            numerical_retry_count=retries,event_solver_optimal=bool(result.status==0),
            event_solver_gap=float(result.mip_gap) if result.mip_gap is not None else None)

    def __call__(self,*args,**kwargs):
        original=integrated_storage.solve_dispatch
        integrated_storage.solve_dispatch=self.solve
        try:result=integrated_storage.dispatch_with_storage(*args,**kwargs)
        finally:integrated_storage.solve_dispatch=original
        gas_demands=args[4] if len(args)>4 else kwargs['gas_demands']
        power_demands=args[5] if len(args)>5 else kwargs['power_demands']
        ratios={n:result['gas_served'][int(n.split('_')[1])]/gas_demands[int(n.split('_')[1])]
                for n in self.targets if n.startswith('GUSER_')}
        ratios.update({n:result['power_served'][int(n.split('_')[1])]/power_demands[int(n.split('_')[1])]
                for n in self.targets if n.startswith('PUSER_')})
        ratios['GAS_SYSTEM']=float(np.mean([v for n,v in ratios.items() if n.startswith('GUSER_')]))
        ratios['POWER_SYSTEM']=float(np.mean([v for n,v in ratios.items() if n.startswith('PUSER_')]))
        ratios['IES_SYSTEM']=min(ratios['GAS_SYSTEM'],ratios['POWER_SYSTEM'])
        for node,target in self.targets.items():self.debt[node]=max(0.,self.debt[node]+target-int(ratios[node]>=.98))
        self.trace.append(dict(hour=len(self.trace),ratios=ratios,debt=dict(self.debt),
                              optimal=result['event_solver_optimal'],gap=result['event_solver_gap']))
        return result
