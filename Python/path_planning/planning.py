"""Three-dimensional search with clearance-adjusted endpoints and safe B-splines."""
import numbers
import numpy as np
from scipy.interpolate import make_interp_spline
import algorithm
import objective
from terrain import sample_height


def adjust_endpoints(node_positions,terrain_map,settings):
    """Return a copied (N,3) array; raise low Z to inflated terrain + minimum.

    XY and already-safe Z are unchanged. Unknown/out-of-map terrain is rejected.
    Main uses these same coordinates for allocation, planning and visualization.
    """
    adjusted_node_positions=objective.metrics._path(node_positions).copy()
    heights,inside=sample_height(terrain_map,adjusted_node_positions[:,:2])
    invalid=np.flatnonzero(~inside|~np.isfinite(heights))
    if len(invalid):
        raise ValueError(f'Endpoint node {invalid[0]}: outside map or unknown terrain height.')
    adjusted_node_positions[:,2]=np.maximum(adjusted_node_positions[:,2],heights+settings['minimum_clearance'])
    return adjusted_node_positions


def decode(position,start_position,end_position,intermediate_points):
    genes=np.asarray(position,dtype=float)
    if genes.shape!=(3*intermediate_points,) or not np.isfinite(genes).all():
        raise ValueError('position must have shape (3*K,) and finite values.')
    genes=genes.reshape(intermediate_points,3)
    increments = np.empty_like(genes)
    increments[:, 0] = genes[:, 0] * np.cos(genes[:, 1])
    increments[:, 1] = genes[:, 0] * np.sin(genes[:, 1])
    increments[:, 2] = genes[:, 2]
    path = np.empty((intermediate_points + 2, 3))
    path[0], path[-1] = start_position, end_position
    path[1:-1] = np.asarray(start_position) + np.cumsum(increments, axis=0)
    return path


def _decode_paths(positions, start, end, count):
    """Decode a validated batch with the same per-path cumulative sums."""
    genes = np.asarray(positions, dtype=float).reshape(len(positions), count, 3)
    increments = np.empty_like(genes)
    increments[..., 0] = genes[..., 0] * np.cos(genes[..., 1])
    increments[..., 1] = genes[..., 0] * np.sin(genes[..., 1])
    increments[..., 2] = genes[..., 2]
    paths = np.empty((len(genes), count + 2, 3))
    paths[:, 0], paths[:, -1] = start, end
    paths[:, 1:-1] = start + np.cumsum(increments, axis=1)
    return paths


def _sample_bspline_interval(spline,start_arc,end_arc,segment_length,interpolation_step):
    """Approximate curve arc length, then sample without long output chords."""
    probe_count=max(16,4*int(np.ceil(segment_length/interpolation_step)))
    for _ in range(6):
        probe_parameter=np.linspace(start_arc,end_arc,probe_count+1)
        probe=spline(probe_parameter)
        probe_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(probe,axis=0),axis=1))]
        if not np.isfinite(probe_arc).all():
            return np.full((3,3),np.nan)
        sample_count=max(1,int(np.ceil(probe_arc[-1]/interpolation_step)))
        query=np.interp(np.linspace(0.,probe_arc[-1],sample_count+1),probe_arc,probe_parameter)
        candidate=spline(query)
        if np.max(np.linalg.norm(np.diff(candidate,axis=0),axis=1))<=interpolation_step*(1+1e-8):
            return candidate
        probe_count*=2
    # Caller uses dense original-line fallback if a curve could not be sampled.
    return candidate


def interpolate_safe(raw_path,terrain_map,settings,task_positions=None):
    """Return (final_path, fallback_segment_count), preserving all original nodes.

    Arc-length-parameterized interpolating B-spline, degree min(3,N-1).
    Each output interval is checked against the existing continuous polyline
    terrain checks. Unsafe/nonfinite intervals revert to the dense original line.
    An unsafe original line is not repaired here; final evaluation reports it.
    """
    interpolation_step=settings['interpolation_step']
    if (isinstance(interpolation_step,(bool,np.bool_)) or
            not isinstance(interpolation_step,numbers.Real) or
            not np.isfinite(interpolation_step) or interpolation_step<=0):
        raise ValueError('interpolation_step must be a finite positive real number.')
    raw_path=objective.metrics._path(raw_path)
    if not len(raw_path):
        return raw_path.copy(),0
    raw_path=raw_path[np.r_[True,np.linalg.norm(np.diff(raw_path,axis=0),axis=1)>1e-12]]
    if len(raw_path)<2:
        return raw_path.copy(),0
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(raw_path,axis=0),axis=1))]
    if not np.isfinite(arc).all() or np.any(np.diff(arc)<=0):
        raise ValueError('Path arc parameters must be finite and strictly increasing.')
    degree=min(3,len(raw_path)-1)
    boundary_conditions=None
    if degree==3:
        start_tangent=(raw_path[1]-raw_path[0])/(arc[1]-arc[0])
        end_tangent=(raw_path[-1]-raw_path[-2])/(arc[-1]-arc[-2])
        boundary_conditions=([(1,start_tangent)],[(1,end_tangent)])
    spline=make_interp_spline(arc,raw_path,k=degree,bc_type=boundary_conditions,axis=0)
    segments=[]
    fallback=0
    for k in range(len(arc)-1):
        segment_length=arc[k+1]-arc[k]
        candidate=_sample_bspline_interval(spline,arc[k],arc[k+1],segment_length,interpolation_step)
        # Preserve exact inspection nodes, even if interpolation roundoff occurs.
        candidate[0],candidate[-1]=raw_path[k],raw_path[k+1]
        sampled=(np.isfinite(candidate).all() and
                 np.max(np.linalg.norm(np.diff(candidate,axis=0),axis=1))<=interpolation_step*(1+1e-8))
        if not sampled or not objective.path_metrics(candidate,terrain_map,settings,task_positions)['feasible']:
            sample_count=max(1,int(np.ceil(segment_length/interpolation_step)))
            ratio=np.linspace(0.,1.,sample_count+1)
            candidate=raw_path[k]+ratio[:,None]*(raw_path[k+1]-raw_path[k])
            candidate[0],candidate[-1]=raw_path[k],raw_path[k+1]
            fallback+=1
        segments.append(candidate if k==0 else candidate[1:])
    return np.vstack(segments),fallback


def plan_leg(start_position,end_position,baseline_path,terrain_map,reference_paths,base_position,
             algorithm_name,options,settings,task_positions=None,rng=None,*,reference_length=None,experiment_controls=None):
    """Plan between raised endpoints; returned path starts/ends at adjusted XYZ."""
    controls={} if experiment_controls is None else dict(experiment_controls)
    if any(key not in ('local_initialization','early_stop','evaluation_cap','evaluation_cache') or not isinstance(value,(bool,np.bool_)) for key,value in controls.items()):
        raise ValueError('Invalid path experiment controls')
    cache=None
    start_position,end_position,base_position=adjust_endpoints(
        np.vstack((start_position,end_position,base_position)),terrain_map,settings)
    if task_positions is not None:
        task_positions=adjust_endpoints(task_positions,terrain_map,settings)
    if reference_length is None:
        reference_length=float(np.linalg.norm(end_position-start_position))
    reference_length=objective.functions._length_reference(reference_length)
    # Freeze this reference for baseline, all candidates and final comparison.
    def evaluate_path(path):
        return objective.leg(path,terrain_map,reference_paths,base_position,settings,task_positions,
                             reference_length=reference_length)
    if np.linalg.norm(start_position-end_position)<1e-12:
        path=np.vstack((start_position,end_position))
        value,metrics=evaluate_path(path)
        return dict(path=path,fitness=value,metrics=metrics,optimizer=None,used_baseline=True,reference_length=reference_length)
    baseline_path=objective.metrics._path(baseline_path).copy() if baseline_path is not None else np.empty((0,3))
    if len(baseline_path)<2:
        baseline_path=np.vstack((start_position,end_position))
    else:
        baseline_path[0],baseline_path[-1]=start_position,end_position
    baseline_fitness,baseline_metrics=evaluate_path(baseline_path)
    count=settings['intermediate_points']
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(baseline_path,axis=0),axis=1))]
    keep=np.r_[True,np.diff(arc)>1e-12]
    arc,unique_path=arc[keep],baseline_path[keep]
    radius_limit=max(2*max(arc[-1],np.linalg.norm(end_position-start_position))/(count+1),terrain_map['grid_resolution'])
    lower=np.tile([0.,-np.pi,-settings['maximum_vertical_step']],(count,1))
    upper=np.tile([radius_limit,np.pi,settings['maximum_vertical_step']],(count,1))
    seed=None
    if baseline_metrics['feasible'] and len(baseline_path)==count+2:
        increment=np.diff(baseline_path[:count+1],axis=0)
        candidate=np.column_stack((np.linalg.norm(increment[:,:2],axis=1),np.arctan2(increment[:,1],increment[:,0]),increment[:,2]))
        if np.all(candidate>=lower) and np.all(candidate<=upper):
            reconstructed=decode(candidate.ravel(),start_position,end_position,count)
            value,metrics=evaluate_path(reconstructed)
            if metrics['feasible'] and np.max(np.abs(reconstructed-baseline_path))<=1e-9 and abs(value-baseline_fitness)<=1e-9*max(1,abs(baseline_fitness)):
                seed=candidate
    if seed is None:
        query=np.linspace(0,arc[-1],count+2)
        seed_path=np.column_stack([np.interp(query,arc,unique_path[:,axis]) for axis in range(3)])
        seed_path[0],seed_path[-1]=start_position,end_position
        increment=np.diff(seed_path[:count+1],axis=0)
        seed=np.column_stack((np.linalg.norm(increment[:,:2],axis=1),np.arctan2(increment[:,1],increment[:,0]),increment[:,2]))
        seed=np.clip(seed,lower,upper)
    integrated = algorithm_name == 'PairNet_dual_value_gate_explore'
    recent_feasible={}
    def fitness_fcn(position, *, _batch=False):
        if integrated and not _batch:recent_feasible.clear()
        value,metrics=evaluate_path(decode(position,start_position,end_position,count))
        if integrated:recent_feasible[np.asarray(position,dtype=float).tobytes()]=bool(metrics['feasible'])
        return value
    if integrated:
        def cpu_batch(positions,_scalar=fitness_fcn):
            recent_feasible.clear()
            return np.asarray([_scalar(p,_batch=True) for p in positions],dtype=float)
        fitness_fcn.evaluate_batch=cpu_batch
    point_count=count+2
    if (settings.get('compute_backend','cpu')=='gpu' and point_count<=256 and
        (point_count-1)*(len(terrain_map['x_edges'])+len(terrain_map['y_edges'])+2)<=1_048_576):
        from objective.gpu_leg import GpuLegEvaluator
        maximum_length=(2*count*np.hypot(radius_limit,settings['maximum_vertical_step'])+
                        np.linalg.norm(end_position-start_position))
        if integrated:
            from fast_runtime import PackedLegEvaluator
            evaluator_type = PackedLegEvaluator
        else:
            evaluator_type = GpuLegEvaluator
        evaluator = evaluator_type(terrain_map, reference_paths, base_position, settings,
                                   task_positions, point_count, maximum_length, options['population_size'],
                                   reference_length=reference_length)
        def build_paths(positions):
            return _decode_paths(positions, start_position, end_position, count)
        def fitness_fcn(position):
            return float(evaluator.fitness_paths(build_paths(position[None,:]))[0])
        def evaluate_batch(positions):
            return evaluator.fitness_paths(build_paths(positions))
        if integrated:
            def evaluate_batch(positions):
                recent_feasible.clear()
                if not len(positions):return np.empty(0)
                values,metrics=evaluator.fitness_paths(build_paths(positions),include_metrics=True)
                for p,m in zip(positions,metrics):
                    recent_feasible[np.asarray(p,dtype=float).tobytes()]=bool(m[4]<=1e-12)
                return values
            def fitness_fcn(position):
                return float(evaluate_batch(position[None,:])[0])
        fitness_fcn.evaluate_batch=evaluate_batch
    if integrated and experiment_controls is not None:
        from .experiment_controls import EvaluationCache
        cache=EvaluationCache(fitness_fcn,recent_feasible,controls.get('evaluation_cache',False))
        fitness_fcn=cache
    if integrated:
        def evaluated_feasibility(positions):
            positions=np.asarray(positions)
            if positions.dtype.kind not in 'iuf' or positions.ndim!=2 or positions.shape[1]!=3*count or not np.isfinite(positions).all():
                raise ValueError('Expected finite (P,3*K) evaluated positions')
            keys=[np.asarray(p,dtype=float).tobytes() for p in positions]
            if any(key not in recent_feasible for key in keys):
                raise ValueError('Feasibility requested for an unevaluated or stale path candidate')
            return np.asarray([recent_feasible[key] for key in keys],dtype=bool)
        fitness_fcn.evaluated_feasibility=evaluated_feasibility
    if integrated:
        fitness_fcn.path_search_context=dict(points=np.vstack((start_position,end_position)),
            baseline=baseline_path.copy(),terrain=terrain_map,settings=dict(settings),
            tasks=task_positions,reference_length=reference_length)
        if experiment_controls is not None:
            fitness_fcn.path_search_context['experiment_controls']=controls
            fitness_fcn.path_search_context['warm_start_position']=seed.ravel().copy()
        from .node_features import make_node_pair_features
        scene_builder = make_leg_scene_features
        if settings.get('compute_backend') == 'gpu':
            from .fast_scene_features import make_leg_scene_features as scene_builder
        scene_features = scene_builder(
            start_position, end_position, count, terrain_map, settings,
            reference_paths, base_position, task_positions, reference_length)
        fitness_fcn.scene_features = make_node_pair_features(
            scene_features, start_position, end_position, count,
            terrain_map['grid_resolution'])
    if integrated:
        # Charge screening to the original update schedule's FE allowance.
        # For population30 /500 iterations this is44940, not extra FE.
        options=dict(options)
        if options['max_evaluations']==float('inf'):
            options['max_evaluations']=options['population_size']*(1+3*(options['iterations']-1))
        if controls.get('evaluation_cap'):
            natural=options['population_size']*(1+3*(options['iterations']-1))
            options['max_evaluations']=min(options['max_evaluations'],max(1,natural//2))
        from .feasible_search import FeasibleSeedUnavailable
        try:
            optimizer=algorithm.optimize(algorithm_name,fitness_fcn,lower.ravel(),upper.ravel(),options,seed.ravel(),rng=rng)
        except FeasibleSeedUnavailable as error:
            if not baseline_metrics['feasible']:raise
            return dict(path=baseline_path.copy(),fitness=baseline_fitness,metrics=baseline_metrics,
                optimizer=None,used_baseline=True,reference_length=reference_length,
                initialization_status='geometry_seed_unavailable_baseline_returned',initialization_failure=str(error))
        optimizer['diagnostics']['online_evaluation_cap']=options['max_evaluations']
        if cache is not None:
            optimizer['diagnostics']['evaluation_cache']=cache.stats.copy()
            if cache.stats['requests']!=optimizer['evaluations']:
                raise RuntimeError('Cache requests and optimizer FE differ')
    else:
        optimizer=algorithm.optimize(algorithm_name,fitness_fcn,lower.ravel(),upper.ravel(),options,seed.ravel(),rng=rng)
    path=decode(optimizer['best_position'],start_position,end_position,count)
    fitness,metrics=evaluate_path(path)
    used_baseline=False
    if (baseline_metrics['feasible'] and (not metrics['feasible'] or baseline_fitness<fitness)) or (not baseline_metrics['feasible'] and not metrics['feasible'] and baseline_fitness<fitness):
        path,fitness,metrics,used_baseline=baseline_path.copy(),baseline_fitness,baseline_metrics,True
    return dict(path=path,fitness=fitness,metrics=metrics,optimizer=optimizer,used_baseline=used_baseline,reference_length=reference_length)


def plan_fleet(task_sequences,provider,algorithm_name,options,settings,task_positions=None,rng=None):
    estimates=[]
    for sequence in task_sequences:
        nodes=[0,*sequence,0]
        estimates.append(sum(provider.length(i,j) for i,j in zip(nodes[:-1],nodes[1:])))
    planning_order=np.argsort(-np.asarray(estimates),kind='stable')
    paths=[np.empty((0,3)) for _ in task_sequences]
    reference_paths,records,all_feasible=[],[],True
    for m in planning_order:
        sequence=task_sequences[m]
        if not sequence:
            continue
        nodes=[0,*sequence,0]
        segments=[]
        for k,(i,j) in enumerate(zip(nodes[:-1],nodes[1:]),1):
            result=plan_leg(provider.node_positions[i],provider.node_positions[j],provider.edge_path(i,j),
                            provider.terrain_map,reference_paths,provider.node_positions[0],algorithm_name,
                            options,settings,task_positions,rng,reference_length=provider.length(i,j))
            provider.observe_leg(i,j,result['path'],bool(result['metrics']['feasible']))
            segments.append(result['path'] if k==1 else result['path'][1:])
            records.append(dict(uav_id=int(m)+1,leg_index=k,from_node=i,to_node=j,
                                length=result['metrics']['length'],reference_length=result['reference_length'],
                                 fitness=result['fitness'],feasible=result['metrics']['feasible'],
                                constraint_violation=result['metrics']['constraint_violation'],used_baseline=result['used_baseline'],
                                evaluations=0 if result['optimizer'] is None else result['optimizer']['evaluations'],
                                optimizer=result['optimizer'],path=result['path']))
            if 'initialization_status' in result:
                records[-1]['initialization_status']=result['initialization_status']
                records[-1]['initialization_failure']=result['initialization_failure']
            all_feasible &= result['metrics']['feasible']
        paths[m]=np.vstack(segments)
        reference_paths.append(paths[m])
    return dict(paths=paths,leg_records=records,planning_order=planning_order+1,all_feasible=bool(all_feasible))


def backtracking_metrics(path):
    """Return reverse horizontal travel and excess vertical travel, in metres.

    Horizontal direction is this leg's start-to-end XY vector. Excess vertical
    travel is total |dZ| minus the unavoidable endpoint height difference.
    A closed/vertical leg has no horizontal reference direction.
    """
    path=objective.metrics._path(path)
    if len(path)<2:
        return dict(backward_distance=0.,vertical_excess=0.)
    direction=path[-1,:2]-path[0,:2]
    norm=np.linalg.norm(direction)
    backward=0. if norm<=1e-12 else float(np.maximum(
        -(np.diff(path[:,:2],axis=0)@(direction/norm)),0.).sum())
    vertical=float(np.abs(np.diff(path[:,2])).sum()-abs(path[-1,2]-path[0,2]))
    return dict(backward_distance=backward,vertical_excess=max(0.,vertical))


def simplify_backtracking(raw_path,terrain_map,settings,task_positions=None):
    """Return (processed_path, removed_node_count, unsafe_shortcut_count).

    Input is ONE task-to-task/base leg, a finite (K,3) array. Return an owned
    copy; preserve both mandatory endpoints. Only windows with reverse XY
    travel or repeated climbs/descents may be shortened. A shortcut must pass
    the existing continuous terrain/clearance checks and cannot increase either
    motion measure. Necessary obstacle detours remain. No RNG or search change.
    """
    processed_path=objective.metrics._path(raw_path).copy()
    removed_node_count=unsafe_shortcut_count=0
    while len(processed_path)>2:
        direction=processed_path[-1,:2]-processed_path[0,:2]
        norm=np.linalg.norm(direction)
        steps=(np.diff(processed_path[:,:2],axis=0)@(direction/norm)
               if norm>1e-12 else np.zeros(len(processed_path)-1))
        dz=np.diff(processed_path[:,2])
        shortcuts=[]
        for start in range(len(processed_path)-2):
            for end in range(start+2,len(processed_path)):
                reverse_xy=np.any(steps[start:end]<-1e-8)
                reverse_z=(np.abs(dz[start:end]).sum()>
                           abs(processed_path[end,2]-processed_path[start,2])+1e-8)
                if not (reverse_xy or reverse_z):
                    continue
                saving=(np.linalg.norm(np.diff(processed_path[start:end+1],axis=0),axis=1).sum()-
                        np.linalg.norm(processed_path[end]-processed_path[start]))
                if saving>1e-8:
                    shortcuts.append((float(saving),start,end))
        shortcuts.sort(key=lambda item:(-item[0],item[1],item[2]))
        previous_motion=backtracking_metrics(processed_path)
        for _,start,end in shortcuts:
            shortcut=processed_path[[start,end]]
            if not objective.path_metrics(shortcut,terrain_map,settings,task_positions)['feasible']:
                unsafe_shortcut_count+=1
                continue
            candidate=np.vstack((processed_path[:start+1],processed_path[end:]))
            candidate_motion=backtracking_metrics(candidate)
            if any(candidate_motion[key]>previous_motion[key]+1e-8 for key in previous_motion):
                continue
            processed_path=candidate
            removed_node_count+=end-start-1
            break
        else:
            break
    return processed_path,removed_node_count,unsafe_shortcut_count


def _interpolate_fleet(paths,terrain_map,settings,task_positions):
    final_paths,fallback_segments=[],[]
    for path in paths:
        dense,fallback=interpolate_safe(path,terrain_map,settings,task_positions)
        final_paths.append(dense)
        fallback_segments.append(fallback)
    return final_paths,np.asarray(fallback_segments,dtype=int)


def _fleet_motion(final_paths,legs_by_uav):
    """Measure actual dense flight on each mandatory leg, never a closed tour."""
    motion=dict(backward_distance=0.,vertical_excess=0.)
    for path,legs in zip(final_paths,legs_by_uav):
        offset=0
        for index,leg in enumerate(legs):
            if not np.array_equal(path[offset],leg[0]):
                raise ValueError('Final path does not preserve a mandatory leg start.')
            if np.linalg.norm(np.diff(leg,axis=0),axis=1).sum()<=1e-12:
                end=offset
            elif index==len(legs)-1:
                end=len(path)-1
            else:
                matches=np.flatnonzero(np.all(path[offset+1:]==leg[-1],axis=1))
                if not len(matches):
                    raise ValueError('Final path does not preserve a mandatory leg end.')
                end=offset+1+int(matches[0])
            if not np.array_equal(path[end],leg[-1]):
                raise ValueError('Final path does not preserve a mandatory leg end.')
            for key,value in backtracking_metrics(path[offset:end+1]).items():
                motion[key]+=value
            offset=end
    return motion


def _accepts_postprocessing(original_fitness,original_metrics,original_motion,
                            candidate_fitness,candidate_metrics,candidate_motion):
    """A whole-fleet guard; a rejected candidate leaves original flight intact."""
    if not np.isfinite(candidate_fitness) or not candidate_metrics['feasible']:
        return False
    if not np.isfinite(original_fitness) or candidate_fitness>original_fitness+1e-12:
        return False
    for key,tolerance in [('total_length',1e-8),('smoothness_cost',1e-12),('conflict_cost',1e-12)]:
        if (not np.isfinite(candidate_metrics[key]) or not np.isfinite(original_metrics[key]) or
            candidate_metrics[key]>original_metrics[key]+tolerance):
            return False
    candidate_distance=candidate_metrics['minimum_inter_uav_distance']
    original_distance=original_metrics['minimum_inter_uav_distance']
    # Infinity is correct for a single UAV/no nonexempt pair; NaN is not.
    if (np.isnan(candidate_distance) or np.isnan(original_distance) or
        candidate_distance<0 or original_distance<0 or candidate_distance<original_distance-1e-8):
        return False
    return all(np.isfinite(candidate_motion[key]) and np.isfinite(original_motion[key]) and
               candidate_motion[key]<=original_motion[key]+1e-8 for key in original_motion)


def postprocess_fleet(fleet,terrain_map,base_position,reference,settings,task_positions=None):
    """Return final paths/metrics plus an explicit whole-fleet fallback decision.

    ``fleet['paths']`` is the original list of (K,3) search paths. Nonempty
    ``leg_records`` must reconstruct those paths in 1-based UAV/leg order.
    Simplification is limited to individual legs, then the SAME full-route
    B-spline is applied. Compare actual dense fleet motion, terrain feasibility,
    objective, length, smoothness and separation. Reject the entire candidate
    if any check worsens. The input fleet, optimizer histories and matrix are
    untouched; no records means original interpolation only.
    """
    raw_paths=[objective.metrics._path(path).copy() for path in fleet['paths']]
    original_paths,original_fallback=_interpolate_fleet(raw_paths,terrain_map,settings,task_positions)
    original_fitness,original_metrics=objective.final(
        original_paths,terrain_map,base_position,reference,settings,task_positions)
    info=dict(accepted=False,reason='no_redundant_nodes',removed_node_count=0,
              candidate_removed_node_count=0,unsafe_shortcut_count=0,
              original_fitness=original_fitness,candidate_fitness=original_fitness)
    result=dict(final_paths=original_paths,interpolation_fallback_segments=original_fallback,
                final_fitness=original_fitness,final_metrics=original_metrics,path_postprocessing=info)
    if not fleet['leg_records']:
        return result
    records_by_uav=[[] for _ in raw_paths]
    for record in fleet['leg_records']:
        uav_id=record['uav_id']
        if (isinstance(uav_id,(bool,np.bool_)) or not isinstance(uav_id,(int,np.integer)) or
            not 1<=uav_id<=len(raw_paths)):
            raise ValueError('leg_records.uav_id must match the 1-based path index.')
        records_by_uav[uav_id-1].append(record)
    legs_by_uav=[];processed_legs_by_uav=[];processed_paths=[]
    for raw_path,records in zip(raw_paths,records_by_uav):
        if any(isinstance(record['leg_index'],(bool,np.bool_)) or
               not isinstance(record['leg_index'],(int,np.integer)) for record in records):
            raise ValueError('leg_records.leg_index must be a 1-based integer.')
        records=sorted(records,key=lambda record:record['leg_index'])
        if [record['leg_index'] for record in records]!=list(range(1,len(records)+1)):
            raise ValueError('leg_records.leg_index must be consecutive from 1.')
        legs=[objective.metrics._path(record['path']).copy() for record in records]
        if any(len(leg)<2 for leg in legs):
            raise ValueError('Each leg record must include both endpoints.')
        if any(not np.array_equal(a[-1],b[0]) for a,b in zip(legs[:-1],legs[1:])):
            raise ValueError('Consecutive leg endpoints do not match.')
        joined=np.vstack([leg if i==0 else leg[1:] for i,leg in enumerate(legs)]) if legs else np.empty((0,3))
        if not np.array_equal(joined,raw_path):
            raise ValueError('leg_records paths do not reconstruct fleet paths.')
        processed_legs=[]
        for leg in legs:
            processed_leg,removed,unsafe=simplify_backtracking(leg,terrain_map,settings,task_positions)
            processed_legs.append(processed_leg)
            info['candidate_removed_node_count']+=removed
            info['unsafe_shortcut_count']+=unsafe
        legs_by_uav.append(legs);processed_legs_by_uav.append(processed_legs)
        processed_paths.append(np.vstack([leg if i==0 else leg[1:] for i,leg in enumerate(processed_legs)])
                               if processed_legs else np.empty((0,3)))
    if not info['candidate_removed_node_count']:
        return result
    candidate_paths,candidate_fallback=_interpolate_fleet(processed_paths,terrain_map,settings,task_positions)
    candidate_fitness,candidate_metrics=objective.final(
        candidate_paths,terrain_map,base_position,reference,settings,task_positions)
    original_motion=_fleet_motion(original_paths,legs_by_uav)
    candidate_motion=_fleet_motion(candidate_paths,processed_legs_by_uav)
    info.update(candidate_fitness=candidate_fitness,original_motion=original_motion,candidate_motion=candidate_motion)
    if _accepts_postprocessing(original_fitness,original_metrics,original_motion,
                              candidate_fitness,candidate_metrics,candidate_motion):
        info.update(accepted=True,reason='accepted',removed_node_count=info['candidate_removed_node_count'])
        result.update(final_paths=candidate_paths,interpolation_fallback_segments=candidate_fallback,
                      final_fitness=candidate_fitness,final_metrics=candidate_metrics)
    else:
        info['reason']='rejected_by_fleet_checks'
    return result


def make_leg_scene_features(start_position, end_position, count, terrain_map, settings,
                            reference_paths, base_position, task_positions, reference_length,
                            *, zero=False):
    """Twelve scene features: sampled clearance and exact full-polyline distance.

    Sampling excludes fixed endpoints, but includes ALL segment midpoints.
    Separation uses the complete candidate and existing base-sphere clipping.
    No objective evaluation, grid-interval feasibility check or curvature call.
    """
    from contextlib import nullcontext
    from objective.gpu_geometry import computation_session, _session
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('count must be a positive integer')
    start = np.asarray(start_position, dtype=float).copy()
    end = np.asarray(end_position, dtype=float).copy()
    base = np.asarray(base_position, dtype=float).copy()
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (start, end, base)):
        raise ValueError('Scene endpoints and base must be finite 3-vectors')
    settings = dict(settings)
    backend = settings.get('compute_backend', 'cpu')
    if backend not in ('cpu', 'gpu'):
        raise ValueError('compute_backend must be cpu or gpu')
    refs = [objective.metrics._path(p).copy() for p in reference_paths]
    refs = [p for p in refs if len(p) >= 2]
    tasks = None if task_positions is None else objective.metrics._path(task_positions).copy()
    reference_length = objective.functions._length_reference(reference_length)
    stats = dict(scene_terrain_samples=0, scene_distance_queries=0,
                 scene_gpu_height_calls=0, scene_cpu_height_calls=0,
                 scene_gpu_distance_calls=0, scene_cpu_distance_calls=0)
    prepared_refs = None
    def features(candidates, reference, _return_details=False):
        nonlocal prepared_refs
        from terrain import sample_height, actual_surface_height
        rows, ref = np.asarray(candidates), np.asarray(reference)
        if (rows.dtype.kind not in 'iuf' or rows.ndim != 2 or rows.shape[1] != 3 * count
                or ref.dtype.kind not in 'iuf' or ref.shape != (3 * count,)
                or not np.isfinite(rows).all() or not np.isfinite(ref).all()):
            raise ValueError('Leg features require finite real (n, 3*K) genes and reference')
        if zero or not len(rows):
            empty = np.zeros((len(rows), 12))
            return (empty, None) if _return_details else empty
        paths = np.stack([decode(row, start, end, count) for row in rows])
        if not np.isfinite(paths).all():
            raise ValueError('Decoded scene paths must be finite')
        samples = np.concatenate((paths[:, 1:-1], .5 * (paths[:, :-1] + paths[:, 1:])), axis=1)
        flat = samples.reshape(-1, 3)
        # Reuse an existing main-run session; direct feature calls own a local one.
        context = computation_session() if backend == 'gpu' and _session.get() is None else nullcontext()
        with context:
            state = _session.get()
            old_gpu_h = 0 if state is None else state.get('height_calls', 0)
            old_gpu_d = 0 if state is None else state.get('distance_calls', 0)
            heights, inside = sample_height(terrain_map, flat[:, :2], compute_backend=backend)
            stats['scene_terrain_samples'] += len(flat)
            height_queries = 1
            clearance = flat[:, 2] - heights
            valid = inside & np.isfinite(clearance)
            checked = clearance.copy()
            required = np.full(len(flat), settings['minimum_clearance'])
            terminal = objective.metrics._terminal_points(flat, terrain_map, settings, tasks)
            if tasks is not None and len(tasks):
                stats['scene_terrain_samples'] += len(tasks)
                height_queries += 1  # Existing terminal metadata query uses CPU.
            if terminal.any():
                surface, surface_inside = actual_surface_height(terrain_map, flat[terminal, :2])
                stats['scene_terrain_samples'] += int(terminal.sum())
                height_queries += 1
                checked[terminal] = flat[terminal, 2] - surface
                required[terminal] = 0.
                valid[terminal] &= surface_inside & np.isfinite(surface)
            margin = (checked - required) / max(settings['desired_clearance'] - settings['minimum_clearance'], 1.)
            margin = np.where(valid, np.clip(margin, -1., 1.), -1.).reshape(len(rows), -1)
            low = (valid & (checked < required - 1e-9)).reshape(len(rows), -1)
            high = (valid & (clearance > settings['maximum_clearance'] + 1e-9)).reshape(len(rows), -1)
            invalid = (~valid).reshape(len(rows), -1)
            distances = np.ones(len(rows))
            queries = len(rows) * len(refs)
            if refs:
                if prepared_refs is None:
                    from objective.conflict import _outside_segments
                    segments = [_outside_segments(other, base, settings['base_exemption_radius']) for other in refs]
                    prepared_refs = (segments, np.vstack([s[0] for s in segments]),
                                      np.vstack([s[1] for s in segments]))
                exact = _scene_prepared_distances(paths, refs, prepared_refs, base,
                    settings['base_exemption_radius'], backend)
                distances = np.clip(exact / settings['safe_distance'], 0., 1.)
            gpu_h = 0 if state is None else state.get('height_calls', 0) - old_gpu_h
            gpu_d = 0 if state is None else state.get('distance_calls', 0) - old_gpu_d
            stats['scene_gpu_height_calls'] += gpu_h
            stats['scene_cpu_height_calls'] += height_queries - gpu_h
            stats['scene_gpu_distance_calls'] += gpu_d
            stats['scene_cpu_distance_calls'] += queries - gpu_d
            stats['scene_distance_queries'] += queries
        vectors = np.diff(paths, axis=1)
        lengths = np.linalg.norm(vectors, axis=2)
        moving = lengths > 1e-12
        climbs = np.abs(np.arctan2(vectors[:, :, 2], np.linalg.norm(vectors[:, :, :2], axis=2)))
        climbs = np.where(moving, climbs / settings['climb_reference_angle'], 0.)
        turning = moving[:, :-1] & moving[:, 1:]
        cosine = np.sum(vectors[:, :-1] * vectors[:, 1:], axis=2) / np.maximum(lengths[:, :-1] * lengths[:, 1:], 1e-24)
        turns = np.where(turning, np.arccos(np.clip(cosine, -1., 1.)) / settings['turn_reference_angle'], 0.)
        result = np.column_stack((margin.min(axis=1), np.quantile(margin, .1, axis=1),
            low.mean(axis=1), high.mean(axis=1), invalid.mean(axis=1),
            np.full(len(rows), bool(refs)), distances,
            np.clip(lengths.sum(axis=1) / reference_length, 0., 8.),
            np.clip(turns.sum(axis=1) / np.maximum(turning.sum(axis=1), 1), 0., 4.),
            np.clip(turns.max(axis=1), 0., 4.),
            np.clip(climbs.sum(axis=1) / np.maximum(moving.sum(axis=1), 1), 0., 4.),
            np.clip(climbs.max(axis=1), 0., 4.)))
        if _return_details:
            return result, dict(paths=paths, margin=margin, valid=valid.reshape(len(rows), -1))
        return result
    features.with_details = lambda candidates, reference: features(candidates, reference, True)
    features.width = 12
    features.is_zero = bool(zero)
    features.stats = stats
    return features


def _scene_prepared_distances(paths, references, prepared, base, radius, backend):
    """Exact feature distances; same per-query CPU/GPU threshold as before.

    Fixed reference clipping is cached per leg. Small CPU queries share a
    bounded pair matrix; queries eligible for the old GPU path retain it.
    """
    from objective.conflict import _outside_segments
    ref_segments, b0, b1 = prepared
    segments = [_outside_segments(path, base, radius) for path in paths]
    result = np.full(len(paths), np.inf)
    cpu_ids = [i for i, (a0, _) in enumerate(segments) if len(a0) and
               (backend == 'cpu' or all(len(a0) * len(ref[0]) < 2048 for ref in ref_segments))]
    if cpu_ids and len(b0):
        a0 = np.vstack([segments[i][0] for i in cpu_ids])
        a1 = np.vstack([segments[i][1] for i in cpu_ids])
        offsets = np.r_[0, np.cumsum([len(segments[i][0]) for i in cpu_ids])]
        values = _scene_cpu_minimum_rows(a0, a1, b0, b1)
        for j, i in enumerate(cpu_ids):
            best = float(values[offsets[j]:offsets[j+1]].min())
            result[i] = 0. if best < 1e-18 else float(np.sqrt(max(best, 0.)))
    gpu_ids = set(range(len(paths))) - set(cpu_ids)
    for i in gpu_ids:
        if not len(segments[i][0]):
            continue
        result[i] = min((objective.minimum_segment_distance(paths[i], other, base, radius,
                        compute_backend=backend) for other in references), default=float('inf'))
    return result


def _scene_cpu_minimum_rows(a0, a1, b0, b1):
    """Original CPU pair formula, retaining operation order and tile sizes."""
    minima = np.full(len(a0), np.inf)
    tiny = np.finfo(float).tiny
    for first in range(0, len(a0), 64):
        p = a0[first:first + 64, None, :]
        u = (a1 - a0)[first:first + 64, None, :]
        best = np.full(len(p), np.inf)
        for second in range(0, len(b0), 256):
            q = b0[None, second:second + 256, :]
            v = (b1 - b0)[None, second:second + 256, :]
            w = p - q
            cross_uv = np.cross(u, v)
            denominator = np.sum(cross_uv ** 2, axis=2)
            nonparallel = denominator > tiny
            safe_denominator = np.where(nonparallel, denominator, 1.)
            s = np.sum(np.cross(v, w) * cross_uv, axis=2) / safe_denominator
            t = np.sum(np.cross(u, w) * cross_uv, axis=2) / safe_denominator
            interior = nonparallel & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
            safe_s, safe_t = np.where(interior, s, 0.), np.where(interior, t, 0.)
            squared = np.sum((w + safe_s[..., None] * u - safe_t[..., None] * v) ** 2, axis=2)
            squared[~interior] = np.inf
            for offset, direction in ((w, v), (w + u, v), (-w, u), (-w + v, u)):
                ratio = np.clip(np.sum(offset * direction, axis=2) / np.maximum(np.sum(direction ** 2, axis=2), tiny), 0., 1.)
                squared = np.minimum(squared, np.sum((offset - ratio[..., None] * direction) ** 2, axis=2))
            best = np.minimum(best, squared.min(axis=1))
        minima[first:first + len(p)] = best
    return minima
