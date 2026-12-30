"""Task IDs and UAV IDs are 1-based; internal base node is 0."""
import numpy as np
import algorithm
import objective


def repair_assignment(assignment, uav_count, *, allow_empty=False):
    """Return validated 1-based owners; normal planning fills empty UAVs.

    allow_empty is reserved for failure replanning; input is never mutated.

    Fill empty UAVs in ID order, taking the last numbered task from the largest
    group. Ties choose the lowest donor UAV ID. No search randomness is used.
    """
    if isinstance(uav_count, (bool, np.bool_)) or not isinstance(uav_count, (int, np.integer)) or uav_count < 1:
        raise ValueError('uav_count must be a positive integer.')
    owners = np.asarray(assignment)
    if (owners.ndim != 1 or owners.dtype.kind not in 'iuf' or
            not np.isfinite(owners).all() or np.any(owners != np.floor(owners)) or
            np.any(owners < 1) or np.any(owners > uav_count)):
        raise ValueError('assignment must contain integer UAV IDs in [1, uav_count].')
    if allow_empty:
        return owners.astype(int, copy=True)
    if len(owners) < uav_count:
        raise ValueError('Each UAV requires at least one task: task_count must be >= uav_count.')
    owners = owners.astype(int, copy=True)
    counts = np.bincount(owners, minlength=uav_count + 1)[1:]
    for empty_owner in np.flatnonzero(counts == 0) + 1:
        donor_owner = int(np.argmax(counts)) + 1
        task_index = np.flatnonzero(owners == donor_owner)[-1]
        owners[task_index] = empty_owner
        counts[donor_owner - 1] -= 1
        counts[empty_owner - 1] += 1
    return owners


def order_assignment(assignment, distance_matrix, uav_count):
    owners = np.asarray(assignment)
    if owners.ndim != 1 or not np.isfinite(owners).all() or np.any(owners != np.floor(owners)):
        raise ValueError('assignment must contain integer UAV IDs.')
    if np.any(owners < 1) or np.any(owners > uav_count):
        raise ValueError('assignment UAV ID is out of range.')
    distances = np.asarray(distance_matrix, dtype=float)
    if distances.shape != (len(owners)+1, len(owners)+1) or not np.isfinite(distances).all():
        raise ValueError('distance_matrix shape must be (N+1,N+1), with finite entries.')
    sequences=[]
    for owner in range(1,uav_count+1):
        remaining=np.flatnonzero(owners==owner)+1
        if not len(remaining):
            sequences.append([])
            continue
        # Nearest closed singleton first. Increasing task IDs break ties.
        first=int(np.argmin(distances[0,remaining]+distances[remaining,0]))
        route=[int(remaining[first])]
        remaining=np.delete(remaining,first)
        while len(remaining):
            nodes=np.array([0,*route,0],dtype=int)
            # Rows = remaining tasks, columns = insertion positions. Row-major
            # argmin implements the reference (increment, task ID, position) tie.
            increments=(distances[nodes[:-1][None,:],remaining[:,None]]+
                        distances[remaining[:,None],nodes[1:][None,:]]-
                        distances[nodes[:-1],nodes[1:]][None,:])
            task_index,insertion=divmod(int(np.argmin(increments)),len(nodes)-1)
            route.insert(insertion,int(remaining[task_index]))
            remaining=np.delete(remaining,task_index)
        sequences.append(route)
    return sequences


def polar_initial_position(node_positions,uav_count):
    """Return (task_count,) genes for contiguous polar groups, owner minus .5.

    Nodes are finite (N+1,3), base first. UAV IDs are 1..M. Increasing polar
    angle and original task ID break ties, matching the reference initial seed.
    No random draws; explicit optimizer/warm-start positions bypass this seed.
    """
    if (isinstance(uav_count,(bool,np.bool_)) or
        not isinstance(uav_count,(int,np.integer)) or uav_count<1):
        raise ValueError('uav_count must be a positive integer.')
    nodes=np.asarray(node_positions)
    if (nodes.dtype.kind not in 'iuf' or nodes.ndim!=2 or nodes.shape[1]!=3 or
        len(nodes)-1<uav_count or not np.isfinite(nodes).all()):
        raise ValueError('node_positions must be finite (N+1,3), with N >= uav_count.')
    offsets=nodes[1:,:2]-nodes[0,:2]
    order=np.argsort(np.arctan2(offsets[:,1],offsets[:,0]),kind='stable')
    initial_position=np.empty(len(nodes)-1,dtype=float)
    for owner,group in enumerate(np.array_split(order,uav_count),1):
        initial_position[group]=owner-.5
    return initial_position


def _route_length(sequence, distances):
    nodes = [0, *sequence, 0]
    return float(sum(distances[a,b] for a,b in zip(nodes[:-1],nodes[1:])))


def _length_two_opt(route, distances):
    # Document-source reference provider: deterministic best improvement.
    route = list(route)
    while len(route) >= 3:
        best, best_length = route, _route_length(route, distances)
        for a in range(len(route)-1):
            for b in range(a+1,len(route)):
                proposal = route[:a]+route[a:b+1][::-1]+route[b+1:]
                length = _route_length(proposal, distances)
                if length+1e-9 < best_length:
                    best, best_length = proposal, length
        if best is route:
            break
        route = best
    return route


def reference_routes(node_positions, uav_count):
    """Fixed EUCLIDEAN reference from the document's actual Python source.

    Polar-angle contiguous grouping, minimum-increment insertion, then 2-opt.
    Extend to empty/idle UAVs without dividing by zero; no search randomness.
    """
    nodes = np.asarray(node_positions,dtype=float)
    distances = np.linalg.norm(nodes[:,None,:]-nodes[None,:,:],axis=2)
    task_ids = np.arange(1,len(nodes))
    offsets = nodes[1:,:2]-nodes[0,:2]
    order = np.lexsort((task_ids,np.linalg.norm(offsets,axis=1),np.arctan2(offsets[:,1],offsets[:,0])))
    sequences=[]
    for group in np.array_split(order,uav_count):
        route=[]
        for index in group:
            task_id=int(index)+1
            proposals=[route[:k]+[task_id]+route[k:] for k in range(len(route)+1)]
            route=min(proposals,key=lambda r:_route_length(r,distances))
        sequences.append(_length_two_opt(route,distances))
    paths=[nodes[[0,*route,0]].copy() if route else np.empty((0,3)) for route in sequences]
    lengths=np.array([_route_length(route,distances) for route in sequences])
    return dict(task_sequences=sequences,paths=paths,total_length=max(float(lengths.sum()),1e-12),
                maximum_length=max(float(lengths.max(initial=0)),1e-12),smoothness_cost=1.)


def optimize(provider,uav_count,algorithm_name,options,reference,settings,initial_position=None,rng=None):
    task_count=len(provider.node_positions)-1
    if task_count < uav_count:
        raise ValueError('Each UAV requires at least one task: task_count must be >= uav_count.')
    if initial_position is None:
        initial_position=polar_initial_position(provider.node_positions,uav_count)
    cache={}
    task_marginal = algorithm_name == 'PairNet_dual_batch_task_marginal'
    cache_hits=0
    ordering_calls=0
    def evaluate(position):
        nonlocal cache_hits,ordering_calls
        owners=np.minimum(uav_count,np.floor(position).astype(int)+1)
        owners=repair_assignment(owners,uav_count)
        if task_marginal:
            key=tuple(owners)
            if key not in cache:
                sequences=order_assignment(owners,provider.distance_matrix,uav_count)
                ordering_calls+=1
        else:
            sequences=order_assignment(owners,provider.distance_matrix,uav_count)
            key=tuple(tuple(route) for route in sequences)
        if key not in cache:
            fitness, _ = objective.task(sequences,provider,reference,settings)
            cache[key]=fitness
        elif task_marginal:
            cache_hits+=1
        return cache[key]
    if task_marginal:
        evaluate.task_search_context = dict(
            uav_count=uav_count,
            distance_matrix=provider.distance_matrix.copy(),
            feasible_matrix=provider.feasible_matrix.copy(),
        )
    optimizer=algorithm.optimize(algorithm_name,evaluate,np.zeros(task_count),np.full(task_count,uav_count),
                                 options,initial_position,rng=rng)
    if task_marginal:
        optimizer['diagnostics'].update(assignment_cache_hits=cache_hits,
            assignment_cache_misses=len(cache),ordering_calls_online=ordering_calls,
            assignment_cache_key='repaired_owners; current_fixed_matrix',
            evaluation_budget_policy='every_submitted_candidate_including_cache_hits')
        if optimizer['evaluations']!=cache_hits+len(cache):raise RuntimeError('Task cache/FE accounting mismatch')
    assignment=np.minimum(uav_count,np.floor(optimizer['best_position']).astype(int)+1)
    assignment=repair_assignment(assignment,uav_count)
    sequences=order_assignment(assignment,provider.distance_matrix,uav_count)
    fitness,metrics=objective.task(sequences,provider,reference,settings)
    accepted=0
    while True:
        best_sequences,best_fitness,best_metrics=sequences,fitness,metrics
        for m,route in enumerate(sequences):
            for a in range(len(route)-1):
                for b in range(a+1,len(route)):
                    candidate=[list(s) for s in sequences]
                    candidate[m]=route[:a]+route[a:b+1][::-1]+route[b+1:]
                    if _route_length(candidate[m],provider.distance_matrix)>=_route_length(route,provider.distance_matrix)-1e-10:
                        continue
                    value,values=objective.task(candidate,provider,reference,settings)
                    if value<best_fitness-1e-12:
                        best_sequences,best_fitness,best_metrics=candidate,value,values
        if best_fitness>=fitness-1e-12:
            break
        sequences,fitness,metrics=best_sequences,best_fitness,best_metrics
        accepted+=1
    return dict(task_sequences=sequences,assignment=assignment,best_position=optimizer['best_position'],
                fitness=fitness,metrics=metrics,optimizer=optimizer,unique_objective_evaluations=len(cache),two_opt_accepted=accepted)
