"""Keep the search, allocation and final-report objective formulas distinct."""
import numbers
import numpy as np
from .metrics import path_metrics, angle_cost, curvature_cost
from .conflict import minimum_segment_distance, conflict_cost


def _length_reference(value):
    """Use metres; coincident endpoints need a nonzero numerical denominator."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value < 0:
        raise ValueError('reference_length must be a finite nonnegative real scalar.')
    return max(float(value), 1e-12)


def leg(path, terrain_map, reference_paths, base_position, settings, task_positions=None, *, reference_length=None):
    """Normalize length by the fixed matrix value, or endpoint distance alone."""
    if reference_length is None:
        points = np.asarray(path)
        reference_length = float(np.linalg.norm(points[-1] - points[0])) if len(points) >= 2 else 0.
    reference_length = _length_reference(reference_length)
    metrics = path_metrics(path, terrain_map, settings, task_positions)
    conflict = sum(max(0., 1-minimum_segment_distance(path, other, base_position,
                   settings['base_exemption_radius'], settings.get('compute_backend', 'cpu'))/settings['safe_distance'])**2 for other in reference_paths)
    metrics['conflict_cost'] = conflict/max(len(reference_paths), 1)
    fitness = (.30*metrics['length']/reference_length + .10*metrics['threat_cost'] + .15*metrics['height_cost'] +
               .20*metrics['smoothness_cost'] + 2*metrics['conflict_cost'] + 1e6*metrics['constraint_violation'])
    return float(fitness), metrics


def task(task_sequences, provider, reference, settings):
    count = len(task_sequences)
    lengths = np.zeros(count)
    paths, hard, angle_sum, angle_count = [], 0., 0., 0
    for m, sequence in enumerate(task_sequences):
        nodes = [0, *sequence, 0]  # task_id k is matrix node k; base is node 0.
        geometry = np.empty((0, 3))
        for i, j in zip(nodes[:-1], nodes[1:]):
            if i == j:
                continue
            lengths[m] += provider.length(i, j)
            hard += not provider.edge_feasible(i, j)
            path = provider.edge_path(i, j)
            geometry = path.copy() if not len(geometry) else np.vstack((geometry, path[1:]))
        paths.append(geometry)
        _, route_sum, route_count = angle_cost(geometry, settings)
        angle_sum += route_sum
        angle_count += route_count
    conflict, minimum, pairs = conflict_cost(paths, provider.node_positions[0], settings)
    total, longest = float(lengths.sum()), float(lengths.max(initial=0))
    cv = float(lengths.std(ddof=0)/lengths.mean()) if lengths.mean() > 1e-12 else 0.
    smoothness = angle_sum/max(angle_count, 1)
    fitness = (0.30*total/reference['total_length'] + 0.30*longest/reference['maximum_length'] +
               .15*cv/np.sqrt(max(count-1, 1)) + .15*smoothness + .10*conflict/max(pairs, 1) + 1e6*hard)
    metrics = dict(route_lengths=lengths, total_length=total, maximum_length=longest,
                   coefficient_of_variation=cv, smoothness_cost=smoothness, conflict_cost=conflict,
                   minimum_inter_uav_distance=minimum, constraint_violation=hard, feasible=hard == 0)
    return float(fitness), metrics


def final(paths, terrain_map, base_position, reference, settings, task_positions=None):
    count = len(paths)
    pm = [path_metrics(path, terrain_map, settings, task_positions) for path in paths]
    lengths = np.array([m['length'] for m in pm])
    curvature = np.array([curvature_cost(path, settings) for path in paths])
    hard = float(sum(m['constraint_violation'] for m in pm))
    total, longest = float(lengths.sum()), float(lengths.max(initial=0))
    smoothness = float(np.sum(lengths*curvature)/max(total, 1e-12))
    cv = float(lengths.std(ddof=0)/lengths.mean()) if lengths.mean() > 1e-12 else 0.
    conflict, minimum, pairs = conflict_cost(paths, base_position, settings)
    fitness = (.30*total/reference['total_length'] + .30*longest/reference['maximum_length'] +
               .15*cv/np.sqrt(max(count-1, 1)) + .15*smoothness/reference['smoothness_cost'] +
               .10*conflict/max(pairs, 1) + 1e6*hard)
    metrics = dict(route_lengths=lengths, total_length=total, maximum_length=longest,
                   coefficient_of_variation=cv, smoothness_cost=smoothness, curvature_costs=curvature,
                   conflict_cost=conflict, minimum_inter_uav_distance=minimum, constraint_violation=hard,
                   feasible=hard <= 1e-12, spatial_separation_satisfied=minimum >= settings['safe_distance']-1e-9,
                   threat_costs=np.array([m['threat_cost'] for m in pm]),
                   height_costs=np.array([m['height_cost'] for m in pm]),
                   terminal_approach_segment_count=sum(m['terminal_approach_segment_count'] for m in pm))
    return float(fitness), metrics
