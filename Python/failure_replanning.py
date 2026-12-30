"""One failure on a constant-speed virtual flight timeline; no wall-clock flight loop."""
import copy
import numbers
from time import perf_counter
from contextlib import contextmanager
import numpy as np
import algorithm
import objective
from path_planning import interpolate_safe, plan_leg
from terrain_matrix_task_cost_provider import CostProvider


def validate_failure(options, uav_count):
    if options.get('mode') not in ('random', 'manual'):
        raise ValueError('failure.mode must be random or manual')
    speed = options.get('speed', 5.)
    if isinstance(speed, bool) or not isinstance(speed, numbers.Real) or not np.isfinite(speed) or speed <= 0:
        raise ValueError('failure.speed must be finite and positive (m/s)')
    if options.get('behavior', 'disappear') not in ('disappear', 'return'):
        raise ValueError('failure.behavior must be disappear or return')
    seed = options.get('seed')
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or not 0 <= seed < 2**32):
        raise ValueError('failure.seed must be an integer in [0, 2**32)')
    if options['mode'] == 'manual':
        uid, time = options.get('uav_id'), options.get('time')
        if isinstance(uid, bool) or not isinstance(uid, numbers.Integral) or not 1 <= uid <= uav_count:
            raise ValueError('manual failure.uav_id must be an existing UAV ID')
        if isinstance(time, bool) or not isinstance(time, numbers.Real) or not np.isfinite(time) or time < 0:
            raise ValueError('manual failure.time must be finite and nonnegative (seconds)')


def _length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _join(paths, fallback):
    paths = [p for p in paths if len(p)]
    if not paths:
        return np.asarray(fallback, dtype=float).reshape(1, 3).copy()
    if any(not np.allclose(a[-1], b[0], atol=1e-8, rtol=0) for a, b in zip(paths[:-1], paths[1:])):
        raise ValueError('Disconnected path pieces')
    return np.vstack([p if i == 0 else p[1:] for i, p in enumerate(paths)])


def _split(path, distance):
    """Split a polyline by travelled metres, preserving the future suffix exactly."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if distance >= arc[-1]:
        return path.copy(), path[-1:].copy()
    k = int(np.searchsorted(arc, distance, side='right')-1)
    k = max(0, k)
    ratio = (distance-arc[k])/(arc[k+1]-arc[k])
    if ratio == 0:
        return path[:k+1].copy(), path[k:].copy()
    position = path[k]+ratio*(path[k+1]-path[k])
    return np.vstack((path[:k+1], position)), np.vstack((position, path[k+1:]))


def make_snapshot(result, options):
    """Arrival completes a task before a failure at the same instant is applied."""
    sequences = result['task_sequences']
    if not sequences or len(result['final_paths']) != len(sequences):
        raise ValueError('Require one initial path per UAV')
    validate_failure(options, len(sequences))
    base = np.asarray(result['scenario']['base_position'], dtype=float)
    tasks = np.asarray(result['scenario']['task_positions'], dtype=float)
    flattened = [t for row in sequences for t in row]
    if sorted(flattened) != list(range(1, len(tasks)+1)):
        raise ValueError('Initial task sequences must cover every task exactly once')
    speed = float(options.get('speed', 5.))
    routes = []
    for row, raw in zip(sequences, result['final_paths']):
        path = objective.metrics._path(raw).copy()
        if not len(path):
            if row:
                raise ValueError('Nonempty task sequence has no flight path')
            path = base[None].copy()
        if not np.allclose(path[[0, -1]], base, atol=1e-7, rtol=0):
            raise ValueError('Initial paths must start and end at base')
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        indices, cursor = [], 0
        for task in row:
            hits = np.flatnonzero(np.linalg.norm(path[cursor:]-tasks[task-1], axis=1) <= 1e-7)
            if not len(hits):
                raise ValueError(f'Final path does not contain mandatory task {task}')
            cursor += int(hits[0]); indices.append(cursor)
        routes.append((path, arc, indices))
    horizon = max(arc[-1]/speed for _, arc, _ in routes)
    seed = options.get('seed')
    if seed is None:
        seed = result['config']['random_seed']
    rng = np.random.default_rng(seed)
    if options['mode'] == 'random':
        if horizon <= 0:
            raise ValueError('No positive-duration flight for random failure')
        time = float(rng.uniform(0., horizon))
        failed = int(rng.integers(1, len(sequences)+1))
    else:
        time, failed = float(options['time']), int(options['uav_id'])
        if time > horizon:
            raise ValueError('Manual failure time exceeds flight horizon')
    statuses = ['pending']*len(tasks)
    owners = np.zeros(len(tasks), dtype=int)
    states = []
    interrupted = None
    for uid, (row, route) in enumerate(zip(sequences, routes), 1):
        path, arc, indices = route
        travelled = min(time*speed, arc[-1])
        history, remaining = _split(path, travelled)
        completed = sum(arc[i] <= travelled+1e-9 for i in indices)
        for task in row[:completed]:
            statuses[task-1], owners[task-1] = 'completed', uid
        current = row[completed] if completed < len(row) else None
        locked = remaining[:1].copy()
        if current is not None:
            end_distance = arc[indices[completed]]-travelled
            locked, _ = _split(remaining, end_distance)
            if uid == failed:
                interrupted = current
                statuses[current-1] = 'interrupted'
            else:
                statuses[current-1], owners[current-1] = 'in_progress', uid
        states.append(dict(uav_id=uid, failed=uid == failed, position=remaining[0].copy(),
                           current_task=current, completed_tasks=list(row[:completed]),
                           history=history, locked_path=locked if uid != failed else remaining[:1].copy()))
    pending = [i+1 for i, state in enumerate(statuses) if state in ('pending','interrupted')]
    return dict(event=dict(mode=options['mode'], time=time, uav_id=failed, seed=seed,
                           behavior=options.get('behavior', 'disappear'), horizon=horizon,
                           speed=speed, interrupted_task=interrupted,
                           position=states[failed-1]['position'].copy()),
                uavs=states, task_statuses=statuses, assignment=owners, pending_tasks=pending)


class _DynamicProblem:
    """One event's fixed matrix, frozen prefixes and original-ID task decoder."""
    def __init__(self, provider, pending, states, reference, settings, return_path):
        self.provider, self.pending, self.states = provider, list(pending), states
        self.reference, self.settings, self.return_path = reference, settings, return_path
        self.starts = list(range(len(provider.node_positions)-len(states), len(provider.node_positions)))
        self.count = len(states)

    def order(self, owners):
        result = []
        for m, start in enumerate(self.starts, 1):
            remaining = [task for task, owner in zip(self.pending, owners) if owner == m]
            row = []
            while remaining:
                chain = [start, *row, 0]
                _, task, position = min((self.provider.length(a, t)+self.provider.length(t, b)-self.provider.length(a, b), t, k)
                    for t in remaining for k, (a, b) in enumerate(zip(chain[:-1], chain[1:])))
                row.insert(position, task); remaining.remove(task)
            result.append(row)
        return result

    def paths(self, owners):
        paths = []
        for state, start, row in zip(self.states, self.starts, self.order(owners)):
            chain = [start, *row, 0]
            pieces = [state['locked_path']]+[self.provider.edge_path(a,b) for a,b in zip(chain[:-1],chain[1:]) if a != b]
            paths.append(_join(pieces, state['position']))
        return paths

    def lengths(self, owners):
        return np.array([_length(state['locked_path'])+sum(self.provider.length(a,b) for a,b in
            zip([start,*row],[*row,0])) for state,start,row in zip(self.states,self.starts,self.order(owners))])

    def feasible(self, owners):
        return all(self.provider.edge_feasible(a,b) for start,row in zip(self.starts,self.order(owners))
                   for a,b in zip([start,*row],[*row,0]))

    def evaluate(self, owners):
        paths = self.paths(owners)
        lengths = self.lengths(owners)
        _, metrics = objective.final(paths+([self.return_path] if len(self.return_path) else []),
            self.provider.terrain_map,self.provider.node_positions[0],self.reference,self.settings,self.provider.task_positions)
        count = len(paths)
        cv = float(lengths.std()/lengths.mean()) if lengths.mean() > 1e-12 else 0.
        hard = metrics['constraint_violation']+int(not self.feasible(owners))
        value = (.30*lengths.sum()/self.reference['total_length']+.30*lengths.max(initial=0)/self.reference['maximum_length']+
                 .15*cv/np.sqrt(max(count-1,1))+.15*metrics['smoothness_cost']/self.reference['smoothness_cost']+
                 .10*metrics['conflict_cost']/max((count*(count-1))//2,1)+1e6*hard)
        return float(value)


def _clock(settings):
    # GPU launches are asynchronous: latency ends only after work has completed.
    if settings.get('compute_backend','cpu') == 'gpu':
        from objective.gpu_geometry import cupy_module
        cupy_module().cuda.get_current_stream().synchronize()
    return perf_counter()


@contextmanager
def _measure(timing, key, settings):
    started = _clock(settings)
    try:
        yield
    finally:
        timing[key] += _clock(settings)-started


def simulate_failure(result, terrain_map, provider, options, *, leg_runner=None, fast_mode=False):
    if not isinstance(fast_mode,(bool,np.bool_)):raise ValueError('fast_mode must be boolean')
    settings = result['config']['objective']
    timing = dict(snapshot_seconds=0.,matrix_seconds=0.,allocation_seconds=0.,
                  path_seconds=0.,validation_seconds=0.)
    started = _clock(settings)
    planner=None
    effective=result
    if fast_mode:
        if leg_runner is not None:raise ValueError('fast_mode and a custom leg_runner cannot be combined')
        from path_planning.replanning import FastLegPlanner
        effective=dict(result,config=copy.deepcopy(result['config']))
        effective['config']['objective']['intermediate_points']=6
        effective['config']['path_optimizer']['iterations']=50
        effective['config']['algorithm']['path']='PairNet_dual_value_gate_explore'
        seed=options.get('seed')
        if seed is None:seed=result['config']['random_seed']
        if seed is None:
            seed=int(np.random.SeedSequence().generate_state(1)[0])
            effective['config']['random_seed']=seed
        planner=FastLegPlanner(effective,terrain_map,provider,seed)
        leg_runner=planner
    record = _simulate_failure(effective,terrain_map,provider,options,timing,leg_runner,require_separation=fast_mode)
    if planner is not None:
        record['path_method']=dict(name='M2',algorithm='PairNet_dual_value_gate_explore',intermediate_points=6,
            iterations=50,population_size=effective['config']['path_optimizer']['population_size'],
            evaluation_cap_fraction=.5,local_initialization=False,early_stop=True,evaluation_cache=True,
            reuse=True,required_separation=settings['safe_distance'])
        record['path_profile']=planner.stats.copy()
        record['path_diagnostics']=planner.diagnostics

    total = _clock(settings)-started
    timing['other_seconds'] = max(0.,total-sum(timing.values()))
    timing['total_seconds'] = total
    record['timing'] = timing
    record['timing_scope'] = ('Wall-clock failure handling in the initialized process; includes snapshot, '
        'matrix preparation, allocation, paths/interpolation and final validation; excludes initial '
        'planning, plotting and output I/O. GPU stream synchronized at timing boundaries.')
    return record


def _simulate_failure(result, terrain_map, provider, options, timing, leg_runner=None, require_separation=False):
    """Build a candidate privately and publish it only after whole-fleet checks.

    The original result, provider, options and in-progress path coordinates are
    never mutated. Spatial separation retains the existing soft-cost policy.
    """
    settings = result['config']['objective']
    with _measure(timing,'snapshot_seconds',settings):
        snapshot = make_snapshot(result, options)
        event = snapshot['event']
        states = [s for s in snapshot['uavs'] if not s['failed']]
        pending = snapshot['pending_tasks']
        settings, config = result['config']['objective'], result['config']
        rng = np.random.default_rng(event['seed'])
        record = dict(snapshot=snapshot, accepted=False, reason='', task_sequences=[[] for _ in snapshot['uavs']],
                      assignment=snapshot['assignment'].copy(), future_paths=[np.empty((0,3)) for _ in snapshot['uavs']],
                      evaluation_counts=dict(task=0,path=0,total=0), leg_records=[], task_optimizer=None,
                      task_order_matrix=np.zeros((len(snapshot['uavs']),0),dtype=int))
        for state in states:
            record['future_paths'][state['uav_id']-1] = state['locked_path'].copy()
        # The last normal UAV can fail too: report unserved tasks explicitly.
        if not states and pending and event['behavior'] == 'disappear':
            record['reason'] = 'no_surviving_uav'
            return record
    failed_return = np.empty((0,3))
    try:
        # All old task edges and observation history retain their original IDs.
        with _measure(timing,'matrix_seconds',settings):
            nodes = np.vstack((provider.node_positions, [s['locked_path'][-1] for s in states])) if states else provider.node_positions.copy()
            work = CostProvider(nodes,terrain_map,settings,config['matrix'],task_positions=provider.task_positions)
            n = len(provider.node_positions)
            for name in ('distance_matrix','initial_distance_matrix','feasible_matrix','observation_count',
                         'success_count','failure_count','best_feasible_length','last_attempt_feasible'):
                getattr(work,name)[:n,:n] = getattr(provider,name).copy()
            for name in ('best_paths','last_attempt_paths'):
                for i in range(n):
                    for j in range(n):
                        getattr(work,name)[i][j] = copy.deepcopy(getattr(provider,name)[i][j])
        failed_state = snapshot['uavs'][event['uav_id']-1]
        def plan(start, end, baseline, references, ref_length, uid, target):
            with _measure(timing,'path_seconds',settings):
                if leg_runner is None:
                    leg = plan_leg(start,end,baseline,terrain_map,references,provider.node_positions[0],
                        config['algorithm']['path'],config['path_optimizer'],settings,provider.task_positions,rng,reference_length=ref_length)
                    path, _ = interpolate_safe(leg['path'],terrain_map,settings,provider.task_positions)
                    if not objective.path_metrics(path,terrain_map,settings,provider.task_positions)['feasible']:
                        raise RuntimeError(f'No feasible path for UAV {uid} to node {target}')
                else:
                    leg, path = leg_runner(start,end,baseline,references,ref_length,uid,target)
                record['evaluation_counts']['path'] += 0 if leg['optimizer'] is None else leg['optimizer']['evaluations']
                record['leg_records'].append(dict(uav_id=uid,to_node=target,path=path,fitness=leg['fitness']))
                return path
        if event['behavior'] == 'return':
            start, base = failed_state['position'], provider.node_positions[0]
            with _measure(timing,'matrix_seconds',settings):
                auxiliary = CostProvider(np.vstack((base,start)),terrain_map,settings,config['matrix'],task_positions=provider.task_positions)
            failed_return = plan(start,base,auxiliary.edge_path(1,0),[s['locked_path'] for s in states],auxiliary.length(1,0),event['uav_id'],0)
            if not require_separation:
                record['future_paths'][event['uav_id']-1] = failed_return.copy()
        if not states:
            if len(failed_return):record['future_paths'][event['uav_id']-1]=failed_return.copy()
            record.update(accepted=not bool(pending),reason='no_surviving_uav' if pending else 'all_tasks_completed')
            return record
        with _measure(timing,'allocation_seconds',settings):
            problem = _DynamicProblem(work,pending,states,result['reference'],settings,failed_return)
            if pending:
                cache = {}
                def evaluate(position):
                    owners = np.minimum(len(states),np.floor(position).astype(int)+1)
                    key = tuple(owners)
                    if key not in cache:
                        cache[key] = problem.evaluate(owners)
                    return cache[key]
                indices = [0,*pending]
                evaluate.task_search_context = dict(uav_count=len(states),allow_empty=True,dynamic_problem=problem,
                    distance_matrix=work.distance_matrix[np.ix_(indices,indices)].copy(),
                    feasible_matrix=work.feasible_matrix[np.ix_(indices,indices)].copy())
                uid_to_owner = {s['uav_id']:i+1 for i,s in enumerate(states)}
                old = np.asarray(result['assignment'])
                initial = np.array([uid_to_owner.get(int(old[t-1]),i%len(states)+1)-.5 for i,t in enumerate(pending)])
                optimizer = algorithm.optimize(config['algorithm']['task'],evaluate,np.zeros(len(pending)),
                    np.full(len(pending),len(states)),config['task_optimizer'],initial,rng)
                owners = np.minimum(len(states),np.floor(optimizer['best_position']).astype(int)+1)
                record['task_optimizer'] = optimizer
                record['evaluation_counts']['task'] = optimizer['evaluations']
            else:
                owners = np.empty(0,dtype=int)
            rows = problem.order(owners)
            if sorted(t for row in rows for t in row) != sorted(pending):
                raise RuntimeError('Candidate lost or duplicated pending tasks')
        candidate = [p.copy() for p in record['future_paths']]
        if len(failed_return):candidate[event['uav_id']-1]=failed_return.copy()
        for m,(state,start,row) in enumerate(zip(states,problem.starts,rows)):
            references = ([failed_return] if len(failed_return) else [])
            references += [candidate[s['uav_id']-1] for s in states if s['uav_id'] != state['uav_id']]
            chain = [start,*row,0]
            pieces = [state['locked_path']]
            for a,b in zip(chain[:-1],chain[1:]):
                path = plan(work.node_positions[a],work.node_positions[b],work.edge_path(a,b),references,
                            work.length(a,b),state['uav_id'],b)
                if len(path) >= 2:
                    work.observe_leg(a,b,path,True)
                pieces.append(path)
            future = _join(pieces,state['position'])
            if not np.array_equal(future[:len(state['locked_path'])],state['locked_path']):
                raise RuntimeError('Locked current-task path was modified')
            candidate[state['uav_id']-1] = future
        with _measure(timing,'validation_seconds',settings):
            fitness,metrics = objective.final(candidate,terrain_map,provider.node_positions[0],result['reference'],settings,provider.task_positions)
            if not metrics['feasible']:
                raise RuntimeError('Candidate fails final terrain checks')
            if require_separation and not (metrics['spatial_separation_satisfied'] and
                    metrics['minimum_inter_uav_distance']>=settings['safe_distance']-1e-9):
                record['rejected_candidate_metrics']=copy.deepcopy(metrics)
                raise RuntimeError('minimum_separation_not_met: '
                    f"{metrics['minimum_inter_uav_distance']:.6f} m < {settings['safe_distance']:.6f} m")
            sequences = [[] for _ in snapshot['uavs']]
            assignment = snapshot['assignment'].copy()
            for state,row in zip(states,rows):
                uid = state['uav_id']
                current = state['current_task']
                sequences[uid-1] = ([current] if current is not None else [])+row
                for task in row:
                    assignment[task-1] = uid
            matrix = np.zeros((len(sequences),max(map(len,sequences),default=0)),dtype=int)
            for i,row in enumerate(sequences):
                matrix[i,:len(row)] = row
            record.update(accepted=True,reason='replanned',task_sequences=sequences,assignment=assignment,
                          future_paths=candidate,task_order_matrix=matrix,final_fitness=fitness,final_metrics=metrics,
                          matrix_state=work.snapshot())
    except (RuntimeError, ValueError) as error:
        record['reason'] = str(error)
    finally:
        record['evaluation_counts']['total'] = sum(record['evaluation_counts'][key] for key in ('task','path'))
    return record
