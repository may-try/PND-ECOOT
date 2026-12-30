"""Path metrics use metres/radians; an empty path has shape (0, 3)."""
import numpy as np
from terrain import sample_height, resample_polyline, actual_surface_height


def _path(path):
    values = np.asarray(path)
    if np.iscomplexobj(values):
        raise ValueError('Path must be real.')
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('Path must be a finite (K, 3) array.')
    return values


def angle_cost(path, settings):
    """Equation (9): mean over valid climbs and adjacent valid turns."""
    path = _path(path)
    vectors = np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1e-12
    beta = np.arctan2(vectors[valid, 2], np.linalg.norm(vectors[valid, :2], axis=1))
    total = float(np.sum((np.abs(beta) / settings['climb_reference_angle']) ** 2))
    count = len(beta)
    for k in range(1, len(vectors)):
        if valid[k - 1] and valid[k]:
            cosine = np.dot(vectors[k - 1], vectors[k]) / (lengths[k - 1] * lengths[k])
            total += (np.arccos(np.clip(cosine, -1, 1)) / settings['turn_reference_angle']) ** 2
            count += 1
    return float(total / max(count, 1)), float(total), count


def curvature_cost(path, settings):
    """Equations (17)–(18): uniform arc samples, length-weighted curvature."""
    path = _path(path)
    if len(path) < 3:
        return 0.0
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12]]
    if len(path) < 3:
        return 0.0
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    spacing = settings['interpolation_step']
    query = np.unique(np.r_[np.arange(0, arc[-1], spacing), arc[-1]])
    points = np.column_stack([np.interp(query, arc, path[:, axis]) for axis in range(3)])
    vectors = np.diff(points, axis=0)
    ds = np.linalg.norm(vectors, axis=1)
    valid = ds > 1e-12
    vectors, ds = vectors[valid], ds[valid]
    if len(ds) < 2:
        return 0.0
    tangent = vectors / ds[:, None]
    angles = np.arccos(np.clip(np.sum(tangent[:-1] * tangent[1:], axis=1), -1, 1))
    local_ds = (ds[:-1] + ds[1:]) / 2
    normalized = (angles / local_ds) / (settings['turn_reference_angle'] / spacing)
    return float(np.sum(local_ds * normalized ** 2) / np.sum(local_ds))


def _terminal_points(points, terrain_map, settings, task_positions):
    """Only the finite vertical approach column above an explicit task is exempt.

    No added clearance configuration: its upper endpoint is the task's existing
    desired-clearance cruise anchor. Soft costs still use the inflated terrain.
    """
    mask = np.zeros(len(points), dtype=bool)
    if task_positions is None:
        return mask
    tasks = _path(task_positions)
    if not len(tasks) or not len(points):
        return mask
    heights, inside = sample_height(terrain_map, tasks[:, :2])
    upper = np.maximum(tasks[:, 2], heights + settings['desired_clearance'])
    same_xy = np.max(np.abs(points[:, None, :2] - tasks[None, :, :2]), axis=2) <= 1e-8
    columns = (same_xy & inside[None, :] &
               (points[:, None, 2] >= tasks[None, :, 2] - 1e-9) &
               (points[:, None, 2] <= upper[None, :] + 1e-9))
    mask = np.any(columns, axis=1)
    return mask


def terminal_segments(path, terrain_map, settings, task_positions=None):
    """Return a (K-1,) mask; horizontal or oblique segments are never exempt."""
    path = _path(path)
    point_mask = _terminal_points(path, terrain_map, settings, task_positions)
    vertical = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) <= 1e-8
    return vertical & (point_mask[:-1] | point_mask[1:])


def path_metrics(path, terrain_map, settings, task_positions=None):
    """Equations (2)–(9), (13); grid and sample violations are both counted.

    task_positions is an explicit (N,3) context, never inferred from a path.
    The user-authorized vertical approach exception replaces only the low
    clearance hard check with an exact STL nonpenetration check.
    """
    path = _path(path)
    result = dict(length=0., threat_cost=0., height_cost=0., smoothness_cost=0.,
                  angle_sum=0., angle_count=0, constraint_violation=0., feasible=True,
                  terminal_approach_segment_count=0)
    if not len(path):
        return result
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    result['length'] = float(lengths.sum())
    result['smoothness_cost'], result['angle_sum'], result['angle_count'] = angle_cost(path, settings)
    samples, arc = resample_polyline(path, settings['collision_sample_step'])
    h, inside = sample_height(terrain_map, samples[:, :2], compute_backend=settings.get('compute_backend', 'cpu'))
    clearance = samples[:, 2] - h
    finite = inside & np.isfinite(clearance)
    phi = np.zeros(len(samples))
    phi[finite] = (np.maximum(0, settings['desired_clearance'] - clearance[finite]) /
                   max(settings['desired_clearance'] - settings['minimum_clearance'], 1)) ** 2
    if result['length'] > 0:
        result['threat_cost'] = float(np.sum(np.diff(arc) * (phi[:-1] + phi[1:]) / 2) / result['length'])
    if finite.any():
        result['height_cost'] = float(np.mean(((clearance[finite] - settings['desired_clearance']) /
                                               settings['height_reference']) ** 2))
    terminal = _terminal_points(samples, terrain_map, settings, task_positions)
    minimum = np.full(len(samples), settings['minimum_clearance'])
    checked_clearance = clearance.copy()
    if terminal.any():
        actual, actual_inside = actual_surface_height(terrain_map, samples[terminal, :2])
        checked_clearance[terminal] = samples[terminal, 2] - actual
        minimum[terminal] = 0.
        finite[terminal] &= actual_inside & np.isfinite(actual)
    low = finite & (checked_clearance < minimum - 1e-9)
    high = finite & (clearance > settings['maximum_clearance'] + 1e-9)
    hard = float(np.sum(~finite) + np.sum(1 + ((minimum[low] - checked_clearance[low]) /
                   settings['height_reference']) ** 2) + np.sum(((clearance[high] -
                   settings['maximum_clearance']) / settings['height_reference']) ** 2))
    approaches = terminal_segments(path, terrain_map, settings, task_positions)
    result['terminal_approach_segment_count'] = int(approaches.sum())
    # Build all grid-crossing intervals together, then query terrain once.
    # Each segment's original filtered reduction and accumulator order remain.
    if len(path) > 1:
        segment_ids, xy, minz = _grid_intervals(path, terrain_map)
        cell_h, cell_inside = sample_height(
            terrain_map, xy, compute_backend=settings.get('compute_backend', 'cpu'))
        terminal_intervals = approaches[segment_ids]
        required = np.where(terminal_intervals, 0., settings['minimum_clearance'])
        if terminal_intervals.any():
            actual, actual_inside = actual_surface_height(terrain_map, xy[terminal_intervals])
            cell_h[terminal_intervals], cell_inside[terminal_intervals] = actual, actual_inside
        c = minz - cell_h
        valid = cell_inside & np.isfinite(c)
        low = valid & (c < required - 1e-9)
        offsets = np.r_[0, np.cumsum(np.bincount(segment_ids, minlength=len(path)-1))]
        for i in range(len(path)-1):
            left, right = offsets[i:i+2]
            local_low = low[left:right]
            penalties = 1 + ((required[left:right][local_low] - c[left:right][local_low]) /
                             settings['height_reference']) ** 2
            hard += float(np.sum(~valid[left:right]) + np.sum(penalties))
    result['constraint_violation'] = hard
    result['feasible'] = hard <= 1e-12
    return result


def _grid_intervals(path, terrain_map):
    """Batch segment/grid intersections, preserving per-segment unique cuts."""
    # Bound the temporary segment-by-grid-edge matrix for long dense paths.
    if len(path)-1 > 2048:
        blocks = [_grid_intervals(path[first:first+2049], terrain_map)
                  for first in range(0, len(path)-1, 2048)]
        ids = np.concatenate([block[0]+first for block,first in
                              zip(blocks,range(0,len(path)-1,2048))])
        return ids, np.vstack([block[1] for block in blocks]), np.concatenate([block[2] for block in blocks])
    start = path[:-1]
    delta = np.diff(path, axis=0)
    cuts = [np.zeros((len(start), 1)), np.ones((len(start), 1))]
    for axis, edges in enumerate((terrain_map['x_edges'], terrain_map['y_edges'])):
        crossing = np.full((len(start), len(edges)), np.inf)
        np.divide(np.asarray(edges)[None, :] - start[:, axis, None], delta[:, axis, None],
                  out=crossing, where=np.abs(delta[:, axis, None]) > 1e-12)
        cuts.append(crossing)
    cuts = np.concatenate(cuts, axis=1)
    cuts = np.sort(np.where((cuts >= 0) & (cuts <= 1), cuts, np.inf), axis=1)
    left, right = cuts[:, :-1], cuts[:, 1:]
    intervals = (right > left) & np.isfinite(right)
    segment_ids, columns = np.nonzero(intervals)
    left, right = left[intervals], right[intervals]
    middle = (left + right) / 2
    xy = start[segment_ids, :2] + middle[:, None] * delta[segment_ids, :2]
    minz = np.minimum(start[segment_ids, 2] + left * delta[segment_ids, 2],
                      start[segment_ids, 2] + right * delta[segment_ids, 2])
    return segment_ids, xy, minz
