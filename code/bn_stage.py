"""Offline predictive BN fitting and exact finite-context integration."""
from data_paths import DATA_ROOT, CATALOG_PATH
from model_config import EVALUATION_STEPS
from runtime import *
from offline_bn_inference import fit_bn, infer_bn, export_cpts
from service_metrics import bounded_block_interval

BN_FILES=('bn_stage.py','research_checks.py','seasonal_rules.py','engine/service_metrics.py','engine/offline_bn_inference.py','engine/structured_cpds.py','engine/joint_cpd_selection.py')


def read_metrics(path):
    # Default CSV parsing can shift a probability by one ULP, changing the
    # library hash and needlessly invalidating trained/validated checkpoints.
    return pd.read_csv(path,float_precision='round_trip')


def library_spec(actions,months,episodes,seed,sampling="natural"):
    from seasonal_rules import allowed
    return dict(actions=actions,months=months,episodes=episodes,seed=seed,
                code={n:digest(ROOT/n) for n in (*PHYSICAL_FILES,*BN_FILES)},
                input_catalog=digest(CATALOG_PATH),edges=digest(DATA_ROOT/'topology/bn_edges.csv'),
                legal_cells=[(m,a['action_id']) for m in months for a in grid() if a['action_id'] in actions and allowed(m,a)],
                sampling=sampling,numerical_versions={name:importlib.metadata.version(name)
                    for name in ('numpy','scipy','networkx','scikit-learn')})


def fit_cell(out, folders, action, month):
    spec=dict(physical=[digest(p/'completed.json') for p in folders],
              code={n:digest(ROOT/n) for n in BN_FILES},edges=digest(DATA_ROOT/'topology/bn_edges.csv'))
    folder=Path(out)/'bn'/action/f'month_{month:02d}'/signature(spec)[:16]
    if verify(folder,spec):
        return read_metrics(folder/'metrics.csv'),folder
    evidence,detail=collect(folders);_,response=prepared(action)
    weights=evidence.get("trajectory_weight",pd.Series(1.,index=evidence.index)).to_numpy(float)
    from fault_sampling import weighted_block_interval
    weighted=not np.allclose(weights,1.)
    interval=lambda values: weighted_block_interval(values,weights) if weighted else bounded_block_interval(values,block_size=EVALUATION_STEPS)
    from research_checks import component_state_coverage
    coverage=component_state_coverage(evidence)
    table(folder/'component_state_coverage.csv',coverage)
    missing=coverage.loc[~coverage.observed,['node','state']].to_dict('records')
    if missing:
        print(f'[INSUFFICIENT STATE COVERAGE] {action} M{month:02d}: '
              f'{len(missing)} component states absent; diagnostic BN only.',flush=True)
    edges=pd.read_csv(DATA_ROOT/'topology/bn_edges.csv')
    model=fit_bn(evidence,edges,joint_cpd_policy='nested',graph_policy='root_projection')
    probabilities,support=infer_bn(model)
    if not np.allclose(probabilities.groupby('node').probability.sum(),1.,atol=1e-9):
        raise RuntimeError('BN marginals do not normalize')
    save(folder/'model.json',model)
    table(folder/'compact_cpts.csv',export_cpts(model))
    table(folder/'marginals.csv',probabilities);table(folder/'support.csv',support)
    table(folder/'predictive_edges.csv',pd.DataFrame(model['augmented_edges'],columns=['from','to']))
    probabilities=probabilities[probabilities.state.eq('served')].set_index('node').probability
    rows=[]
    for node,goal in targets(response,month).items():
        values=evidence[node].eq('served').to_numpy(float)
        lower,upper=interval(values)
        value=float(probabilities[node])
        rows.append(dict(kind='bn_reliability',node=node,value=value,target=goal,
                         physical_frequency=float(np.average(values,weights=weights)),block_lower=lower,block_upper=upper,
                         point_pass=value>=goal))
    arrays,limits=coverage_arrays(evidence,response,month)
    for node,values in arrays.items():
        lower,upper=interval(values)
        value=float(np.average(values,weights=weights))
        rows.append(dict(kind='original_coverage',node=node,value=value,target=limits[node],
                         physical_frequency=value,block_lower=lower,block_upper=upper,
                         point_pass=value>=limits[node]))
    metrics=pd.DataFrame(rows).assign(action_id=action,month=month,episodes=len(folders),hours=len(evidence),
                                     component_state_support_complete=not missing)
    table(folder/'metrics.csv',metrics)
    storage=detail[detail.resource_type.eq('h2_battery_storage')]
    storage_weights=storage.get("trajectory_weight",pd.Series(1.,index=storage.index)).to_numpy(float)
    save(folder/'storage_summary.json',dict(charge_MWh=float(np.sum(storage.charge_input_MWh*storage_weights)),
         discharge_MWh=float(np.sum(storage.dispatch_to_grid_MWh*storage_weights)),episodes=len(folders),hours=len(evidence),
         totals_scope="balance-weighted sum; not raw sampled energy when importance sampling is enabled",
         zero_usable_initial_energy=True,seasonal_energy_transfer=False))
    save(folder/'inference.json',dict(method='exact_integration_over_finite_training_joint_root_context',
         physical_samples=len(evidence),inference_MC_draws=0,MAPPO_inner_MC_draws=0,
         representation='root-ancestor projected predictive BN, compact tree CPDs',
         missing_expected_component_states=missing,
         sampling="defensive_initial_state_mixture" if weighted else "natural",
         weighted_physical_summary=True,
         independent_trajectory_weight_ESS=float(np.sum(weights[::EVALUATION_STEPS])**2/np.sum(weights[::EVALUATION_STEPS]**2)),
         state_coverage_is_necessary_not_sufficient=True,
         arbitrary_causal_interventions_identified=False,independent_validation=False))
    names=('model.json','compact_cpts.csv','marginals.csv','support.csv','predictive_edges.csv',
           'metrics.csv','storage_summary.json','inference.json','component_state_coverage.csv')
    save(folder/'completed.json',dict(signature=signature(spec),files={n:digest(folder/n) for n in names}))
    print(f'[BN SAVED] {action} M{month:02d} {len(evidence)} states, exact integration',flush=True)
    return metrics,folder


def isolated_fit_cell(out, folders, action, month):
    """Keep native numerical failures local to a resumable BN cell."""
    request_dir=Path(out)/'bn_requests'/action/f'month_{month:02d}'
    request_dir.mkdir(parents=True,exist_ok=True)
    request=request_dir/'request.json'
    save(request,dict(out=str(Path(out).resolve()),folders=[str(p.resolve()) for p in folders],
                      action=action,month=month))
    previous=[int(p.stem.split('_')[-1]) for p in request_dir.glob('attempt_*.log')]
    offset=max(previous,default=-1)+1
    for attempt in range(2):
        log=request_dir/f'attempt_{offset+attempt}.log'
        with log.open('w',encoding='utf-8') as stream:
            try:
                result=subprocess.run([sys.executable,'-X','faulthandler','-u',str(ROOT/'bn_stage.py'),
                                       '--cell-request',str(request.resolve())],
                                      cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
                code=result.returncode
            except subprocess.TimeoutExpired:
                code=124
        if code==0:
            record=json.loads((request_dir/'result.json').read_text(encoding='utf-8'))
            folder=Path(record['folder'])
            if not verify(folder):raise RuntimeError('BN worker returned an incomplete result')
            print(f'[BN CELL COMPLETE] {action} M{month:02d}',flush=True)
            return read_metrics(folder/'metrics.csv'),folder
        print(f'[BN SAME-INPUT RETRY] exit={code}; log={log}',flush=True)
    raise RuntimeError(f'BN cell failed twice; physical samples preserved: {request_dir}')


def library(out,actions,months,episodes,seed,sampling="natural",workers=1):
    from concurrent.futures import ThreadPoolExecutor
    from fault_sampling import design
    from seasonal_rules import allowed
    catalog={a['action_id']:a for a in grid()}
    if not 1<=workers<=32:raise ValueError("workers must be between 1 and 32")
    rows=[];index=[]
    for month in months:
        for action in actions:
            if not allowed(month,catalog[action]):continue
            proposals=design(prepared(action)[0],episodes) if sampling=="defensive" else [None]*episodes
            def run(i):
                return run_episode(Path(out)/'physical',action,month,i,seed,proposal=proposals[i])
            with ThreadPoolExecutor(max_workers=workers) as pool:
                folders=list(pool.map(run,range(episodes)))
            metrics,folder=isolated_fit_cell(out,folders,action,month)
            rows.append(metrics);index.append(dict(month=month,action_id=action,bn_path=str(folder.relative_to(out))))
        print(f'[MONTH LIBRARY COMPLETE] M{month:02d}',flush=True)
    frame=pd.concat(rows,ignore_index=True)
    table(Path(out)/'library/metrics.csv',frame);table(Path(out)/'library/index.csv',pd.DataFrame(index))
    table(Path(out)/'library/actions.csv',pd.DataFrame([a for a in grid() if a['action_id'] in actions]))
    folder=Path(out)/'library'
    save(folder/'completed.json',dict(signature=signature(library_spec(actions,months,episodes,seed,sampling)),
        files={n:digest(folder/n) for n in ('metrics.csv','index.csv','actions.csv')}))
    return frame


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--cell-request',type=Path,required=True)
    args=parser.parse_args()
    request=json.loads(args.cell_request.read_text(encoding='utf-8'))
    _,folder=fit_cell(Path(request['out']),[Path(p) for p in request['folders']],
                      request['action'],int(request['month']))
    save(args.cell_request.parent/'result.json',dict(folder=str(folder.resolve())))
