"""Task allocation → 3D paths → terrain-matrix feedback → final evaluation."""
import argparse
import copy
import secrets
import time
import numpy as np
import terrain
import objective
import task_allocation
import path_planning
from terrain_matrix_task_cost_provider import CostProvider
from scenario_config import MAPS, scenario_config
from validate_inputs import validate_inputs


def main(scenario=None,config=None):
    from objective.gpu_geometry import computation_session
    with computation_session():
        return _run(scenario,config)


def _improves_incumbent(fitness,metrics,incumbent):
    """Compare the same final-path objective; terrain feasibility has priority.

    Spatial separation remains the documented soft objective term. A tie keeps
    the earlier complete solution. Matrix-based task fitness is never compared.
    """
    if not np.isfinite(fitness):
        return False
    if incumbent is None:
        return True
    feasible=bool(metrics['feasible'])
    if feasible!=bool(incumbent['final_metrics']['feasible']):
        return feasible
    return fitness<incumbent['final_fitness']-1e-12


def _run(scenario=None,config=None):
    if scenario is None and config is None:
        scenario,config=scenario_config()
    elif scenario is None or config is None:
        raise ValueError('Pass both scenario and config, or neither.')
    scenario,config=copy.deepcopy(scenario),copy.deepcopy(config)
    validate_inputs(scenario,config)
    scenario['base_position']=np.asarray(scenario['base_position'],dtype=float)
    scenario['task_positions']=np.asarray(scenario['task_positions'],dtype=float)
    input_scenario=copy.deepcopy(scenario)
    if config['random_seed'] is None:
        config['random_seed']=secrets.randbits(32)
    rng=np.random.default_rng(config['random_seed'])
    started=time.perf_counter()
    terrain_map=terrain.load_stl(scenario['stl_file'],config['terrain'])
    settings=config['objective']
    from objective.gpu_geometry import validate_backend, runtime_info
    validate_backend(settings.get('compute_backend','cpu'))
    nodes=path_planning.adjust_endpoints(np.vstack((scenario['base_position'],scenario['task_positions'])),terrain_map,settings)
    scenario['base_position'],scenario['task_positions']=nodes[0].copy(),nodes[1:].copy()
    tasks,base=scenario['task_positions'],scenario['base_position']
    height,inside=terrain.sample_height(terrain_map,base[None,:2])
    clearance=base[2]-height[0]
    if not inside[0] or not np.isfinite(clearance) or not settings['minimum_clearance']-1e-9<=clearance<=settings['maximum_clearance']+1e-9:
        raise ValueError('Adjusted base violates inflated-terrain clearance or map bounds.')
    raised=np.count_nonzero(nodes[:,2]>np.vstack((input_scenario['base_position'],input_scenario['task_positions']))[:,2])
    print(f'Endpoints raised to minimum clearance: {raised}',flush=True)
    print(f"STL: {len(terrain_map['mesh_faces'])} triangles; grid {terrain_map['elevation'].shape}; tasks={len(tasks)}; UAVs={scenario['uav_count']}; seed={config['random_seed']}",flush=True)
    provider=CostProvider(nodes,terrain_map,settings,config['matrix'],task_positions=tasks)
    reference=task_allocation.reference_routes(nodes,scenario['uav_count'])
    reference_lengths,reference_curvature=[],[]
    for path in reference['paths']:
        dense,_=path_planning.interpolate_safe(path,terrain_map,settings,tasks)
        reference_lengths.append(np.linalg.norm(np.diff(dense,axis=0),axis=1).sum())
        reference_curvature.append(objective.curvature_cost(dense,settings))
    reference['smoothness_cost']=max(float(np.dot(reference_lengths,reference_curvature)/max(sum(reference_lengths),1e-12)),1e-12)
    rounds,leg_records=[],[]
    incumbent=None
    previous_sequences,previous_fitness,previous_position=None,float('nan'),None
    stable_count,converged,stop_reason=0,False,'maximum_rounds_reached'
    for round_id in range(1,config['feedback']['maximum_rounds']+1):
        provider.begin_round()
        allocation=task_allocation.optimize(provider,scenario['uav_count'],config['algorithm']['task'],
            config['task_optimizer'],reference,settings,previous_position,rng)
        fleet=path_planning.plan_fleet(allocation['task_sequences'],provider,config['algorithm']['path'],
            config['path_optimizer'],settings,tasks,rng)
        processed=path_planning.postprocess_fleet(fleet,terrain_map,base,reference,settings,tasks)
        final_paths=processed['final_paths']
        fallback_segments=processed['interpolation_fallback_segments']
        final_fitness,final_metrics=processed['final_fitness'],processed['final_metrics']
        path_postprocessing=processed['path_postprocessing']
        accepted_as_best=_improves_incumbent(final_fitness,final_metrics,incumbent)
        if accepted_as_best:
            # Preserve the complete solution independently of mutable caches.
            incumbent=copy.deepcopy(dict(selected_round_id=round_id,allocation=allocation,
                raw_paths=fleet['paths'],final_paths=final_paths,
                interpolation_fallback_segments=np.asarray(fallback_segments),
                final_fitness=final_fitness,final_metrics=final_metrics,
                path_postprocessing=path_postprocessing))
        if incumbent is None:
            raise RuntimeError('No finite final-path objective was obtained; no solution is saved.')
        stable_count=stable_count+1 if allocation['task_sequences']==previous_sequences else 0
        objective_change=abs(allocation['fitness']-previous_fitness)/max(abs(previous_fitness),1e-12) if np.isfinite(previous_fitness) else float('inf')
        oscillation=round_id>=3 and allocation['task_sequences']==rounds[-2]['task_sequences'] and allocation['task_sequences']!=previous_sequences
        for record in fleet['leg_records']:
            record['round_id']=round_id
            leg_records.append(record)
        feedback=config['feedback']
        converged=(round_id>=feedback['minimum_rounds'] and stable_count>=feedback['stable_sequence_rounds'] and
            provider.maximum_round_change<=feedback['matrix_tolerance'] and objective_change<=feedback['objective_tolerance'] and fleet['all_feasible'])
        rounds.append(dict(round_id=round_id,task_fitness=allocation['fitness'],task_sequences=copy.deepcopy(allocation['task_sequences']),
            matrix_relative_change=provider.maximum_round_change,objective_relative_change=objective_change,
            stable_sequence_count=stable_count,all_legs_feasible=fleet['all_feasible'],two_cycle_oscillation=bool(oscillation),
            task_optimizer=allocation['optimizer'],task_metrics=allocation['metrics'],two_opt_accepted=allocation['two_opt_accepted'],
            final_fitness=final_fitness,final_metrics=copy.deepcopy(final_metrics),accepted_as_best=accepted_as_best,
            best_round_id=incumbent['selected_round_id'],best_final_fitness=incumbent['final_fitness'],
            path_postprocessing=copy.deepcopy(path_postprocessing)))
        print(f"Round {round_id}: Ftask={allocation['fitness']:.6g}; dD={provider.maximum_round_change:.3g}; dF={objective_change:.3g}; feasible={int(fleet['all_feasible'])}; Ffinal={final_fitness:.6g}; best_round={incumbent['selected_round_id']}",flush=True)
        print(f"Path postprocessing: accepted={int(path_postprocessing['accepted'])}; removed_nodes={path_postprocessing['removed_node_count']}; reason={path_postprocessing['reason']}",flush=True)
        if converged:
            stop_reason='feedback_converged'
            break
        previous_sequences=copy.deepcopy(allocation['task_sequences'])
        previous_fitness,previous_position=allocation['fitness'],allocation['best_position']
    # Count every completed optimizer call across all feedback rounds.
    # Each batch row is one evaluation; postchecks/2-opt are outside this FE counter.
    task_evaluations=sum(r['task_optimizer']['evaluations'] for r in rounds if r['task_optimizer'] is not None)
    path_evaluations=sum(r['evaluations'] for r in leg_records)
    evaluation_counts=dict(task=task_evaluations,path=path_evaluations,total=task_evaluations+path_evaluations)
    allocation=incumbent['allocation']
    final_fitness,final_metrics=incumbent['final_fitness'],incumbent['final_metrics']
    result=dict(input_scenario=input_scenario,scenario=scenario,config=config,task_sequences=allocation['task_sequences'],assignment=allocation['assignment'],
        raw_paths=incumbent['raw_paths'],final_paths=incumbent['final_paths'],
        interpolation_method='bspline',path_postprocessing=incumbent['path_postprocessing'],
        interpolation_fallback_segments=incumbent['interpolation_fallback_segments'],selected_round_id=incumbent['selected_round_id'],
        task_fitness=allocation['fitness'],task_metrics=allocation['metrics'],final_fitness=final_fitness,
        final_metrics=final_metrics,reference=reference,rounds=rounds,leg_records=leg_records,matrix_state=provider.snapshot(),
        evaluation_counts=evaluation_counts,stop_reason=stop_reason,converged=bool(converged),elapsed_seconds=time.perf_counter()-started,output_directory='')
    if config.get('failure') is not None:
        from failure_replanning import simulate_failure
        result['failure_replanning']=simulate_failure(result,terrain_map,provider,config['failure'],fast_mode=True)
        failure=result['failure_replanning']
        method=failure['path_method'];profile=failure['path_profile']
        print(f"Replanning method: {method['name']}; points={method['intermediate_points']}; iterations={method['iterations']}; reused={profile['reused']}; actual_evaluations={profile['actual_evaluations']}; cache_hits={profile['cache_hits']}",flush=True)
        print(f"FAILURE: t={failure['snapshot']['event']['time']:.6g}s; UAV={failure['snapshot']['event']['uav_id']}; accepted={int(failure['accepted'])}; reason={failure['reason']}",flush=True)
        print(f"Replanning wall time: {failure['timing']['total_seconds']:.6f}s; allocation={failure['timing']['allocation_seconds']:.6f}s; paths={failure['timing']['path_seconds']:.6f}s",flush=True)
    result['computation_info']=runtime_info()
    if config['output']['enabled']:
        from output import save_run
        result['output_directory']=str(save_run(result,terrain_map,config['output']))
    print(f"FINAL: F={final_fitness:.6g}; length={final_metrics['total_length']:.3f}m; terrain_feasible={int(final_metrics['feasible'])}; spatial_separation_satisfied={int(final_metrics['spatial_separation_satisfied'])}; min_separation={final_metrics['minimum_inter_uav_distance']:.3f}m; stop={stop_reason}",flush=True)
    print(f"优化评价次数：任务分配={task_evaluations:,}；航段规划={path_evaluations:,}；合计={evaluation_counts['total']:,}",flush=True)
    return result


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stl',help='Local ASCII or binary STL path; coordinates are metres.')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--compute-backend',choices=['cpu','gpu'])
    parser.add_argument('--task-algorithm')
    parser.add_argument('--path-algorithm')
    parser.add_argument('--task-population',type=int)
    parser.add_argument('--path-population',type=int)
    parser.add_argument('--task-iterations',type=int)
    parser.add_argument('--path-iterations',type=int)
    parser.add_argument('--rounds',type=int,help='Maximum feedback rounds; positive integer, including 1.')
    parser.add_argument('--minimum-rounds',type=int,help='Earliest allowed convergence stop; 1 <= minimum_rounds <= maximum_rounds.')
    parser.add_argument('--failure-mode',choices=['random','manual'])
    parser.add_argument('--failure-time',type=float,help='Manual simulated failure time in seconds.')
    parser.add_argument('--failure-uav',type=int,help='Manual failure UAV ID, 1-based.')
    parser.add_argument('--failure-seed',type=int)
    parser.add_argument('--flight-speed',type=float,default=5.,help='Constant simulation speed in m/s (default 5).')
    parser.add_argument('--failure-behavior',choices=['disappear','return'],default='disappear')
    parser.add_argument('--no-figures',action='store_true')
    parser.add_argument('--no-show',action='store_true',help='Save figures without opening an interactive window.')
    parser.add_argument('--map', choices=MAPS, default='Map1')
    args=parser.parse_args()
    scenario,config=scenario_config(args.map)
    if args.stl is not None: scenario['stl_file']=args.stl
    if args.seed is not None: config['random_seed']=args.seed
    if args.compute_backend is not None: config['objective']['compute_backend']=args.compute_backend
    for stage in ['task','path']:
        name=getattr(args,stage+'_algorithm')
        if name is not None: config['algorithm'][stage]=name
        for key in ['population','iterations']:
            value=getattr(args,stage+'_'+key)
            if value is not None: config[stage+'_optimizer']['population_size' if key=='population' else key]=value
    if args.rounds is not None: config['feedback']['maximum_rounds']=args.rounds
    if args.minimum_rounds is not None: config['feedback']['minimum_rounds']=args.minimum_rounds
    if args.failure_mode is not None:
        config['failure']=dict(mode=args.failure_mode,time=args.failure_time,uav_id=args.failure_uav,
            seed=args.failure_seed,speed=args.flight_speed,behavior=args.failure_behavior)
    elif args.failure_time is not None or args.failure_uav is not None or args.failure_seed is not None:
        parser.error('Specify --failure-mode when supplying failure event arguments.')
    config['output']['figures']=not args.no_figures
    result=main(scenario,config)
    if config['output']['figures'] and not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__=='__main__':
    cli()
