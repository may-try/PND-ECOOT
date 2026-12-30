"""Leg-local exact-coordinate caches and FP64 feature geometry.

Terrain, task coordinates and reference polylines are immutable for one leg.
"""
from functools import lru_cache
import numpy as np
import objective
from .planning import _decode_paths, _scene_prepared_distances


def _terminal_mask_builder(terrain, settings, tasks):
    from terrain import sample_height
    if tasks is None or not len(tasks):
        return lambda points: np.zeros(len(points), dtype=bool)
    heights, inside = sample_height(terrain, tasks[:, :2])
    upper = np.maximum(tasks[:, 2], heights + settings['desired_clearance'])
    lower = tasks[:, 2] - 1e-9
    upper += 1e-9
    order = np.argsort(tasks[:, 0])
    sorted_x = tasks[order, 0]
    if np.all(np.diff(sorted_x) > 4e-8):
        # Each XY sample can match at most one X-coordinate in this terrain.
        def mask(points):
            x, y, z = points.T
            first = np.searchsorted(sorted_x, np.nextafter(x - 2e-8, -np.inf))
            index = order[np.minimum(first, len(order) - 1)]
            return ((np.abs(x - tasks[index, 0]) <= 1e-8) &
                    (np.abs(y - tasks[index, 1]) <= 1e-8) & inside[index] &
                    (z >= lower[index]) & (z <= upper[index]))
        return mask

    def mask(points):
        x, y, z = points.T[:, :, None]
        columns = ((np.abs(x - tasks[:, 0]) <= 1e-8) &
                   (np.abs(y - tasks[:, 1]) <= 1e-8) & inside &
                   (z >= lower) & (z <= upper))
        return np.any(columns, axis=1)
    return mask


class _SurfaceCache:
    """Cache byte-identical XY only; bounded and owned by a single leg."""
    def __init__(self, terrain):
        self.terrain = terrain
        self.values = {}
        self.hits = self.misses = 0

    def __call__(self, xy):
        from terrain import actual_surface_height
        xy = np.ascontiguousarray(xy, dtype=float)
        keys = [point.tobytes() for point in xy]
        missing = {}
        for i, key in enumerate(keys):
            if key not in self.values:
                missing.setdefault(key, i)
        if missing:
            ids = list(missing.values())
            height, inside = actual_surface_height(self.terrain, xy[ids])
            # Clearing changes only cache work, never a returned value.
            if len(self.values) + len(missing) > 4096:
                self.values.clear()
                height, inside = actual_surface_height(self.terrain, xy)
                self.misses += len(xy)
                return height, inside
            self.values.update((key, (height[j], inside[j])) for j, key in enumerate(missing))
        self.misses += len(missing)
        self.hits += len(xy) - len(missing)
        return (np.asarray([self.values[key][0] for key in keys], dtype=float),
                np.asarray([self.values[key][1] for key in keys], dtype=bool))


_PAIR_SOURCE = r'''
#define DBL_MIN 2.2250738585072014e-308
#define NAN __longlong_as_double(0x7ff8000000000000LL)
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
struct V { double x,y,z; };
__device__ V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V add(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V mul(V a,double t){return {a.x*t,a.y*t,a.z*t};}
__device__ V neg(V a){return {-a.x,-a.y,-a.z};}
__device__ double dot(V a,V b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
__device__ V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ double mn(double a,double b){return (isnan(a)||isnan(b))?NAN:fmin(a,b);}
__device__ V read3(const double* a){return {a[0],a[1],a[2]};}
__device__ double endpoint(V o,V d){
    double n=dot(d,d);double t=dot(o,d)/fmax(n,DBL_MIN);
    if(t<0)t=0;if(t>1)t=1;
    V q=sub(o,mul(d,t));return dot(q,q);
}
__device__ double pair_squared(V p,V a1,V q,V b1){
    V u=sub(a1,p),v=sub(b1,q),w=sub(p,q),c=cross(u,v);
    double den=dot(c,c);double safe=den>DBL_MIN?den:1.;
    double s=dot(cross(v,w),c)/safe,t=dot(cross(u,w),c)/safe;
    bool interior=den>DBL_MIN&&s>=0&&s<=1&&t>=0&&t<=1;
    double ss=interior?s:0.,tt=interior?t:0.;
    V r=sub(add(w,mul(u,ss)),mul(v,tt));
    double best=interior?dot(r,r):INFINITY;
    best=mn(best,endpoint(w,v));best=mn(best,endpoint(add(w,u),v));
    best=mn(best,endpoint(neg(w),u));best=mn(best,endpoint(add(neg(w),v),u));
    return best;
}
extern "C" __global__ void feature_minimum(const double* a,int A,
 const double* b,int B,double* out){
    int row=blockIdx.x;double value=INFINITY;
    const double* segments=a+(long long)row*(1+6*A);
    int count=(int)segments[0];
    for(int idx=threadIdx.x;idx<count*B;idx+=blockDim.x){
        int i=idx/B,j=idx%B;const double* aa=segments+1+i*6;
        const double* bb=b+6*j;
        value=mn(value,pair_squared(read3(aa),read3(aa+3),read3(bb),read3(bb+3)));
    }
    __shared__ double values[128];values[threadIdx.x]=value;__syncthreads();
    for(int stride=64;stride;stride/=2){
        if(threadIdx.x<stride)values[threadIdx.x]=mn(values[threadIdx.x],values[threadIdx.x+stride]);
        __syncthreads();
    }
    if(threadIdx.x==0)out[row]=values[0];
}
'''


@lru_cache(maxsize=4)
def _feature_kernel(device):
    from objective.gpu_geometry import cupy_module
    cp = cupy_module()
    return cp.RawKernel(_PAIR_SOURCE, 'feature_minimum',
        options=('--std=c++11', '--fmad=false'))


def _feature_segments(paths, base, radius):
    """Clip candidate segments in batches, retaining each path's segment order."""
    starts, ends = paths[:, :-1], paths[:, 1:]
    directions = ends - starts
    squared_lengths = np.sum(directions * directions, axis=2)
    borderline = (squared_lengths > .5e-24) & (squared_lengths < 2e-24)
    if borderline.any():
        selected = directions[borderline]
        squared_lengths[borderline] = np.vecdot(selected, selected)
    valid = squared_lengths >= 1e-24
    reconstructed_ends = starts + directions
    if radius <= 0:
        return [(a[keep], b[keep]) for a, b, keep in zip(starts, reconstructed_ends, valid)]

    lower = np.minimum(starts, ends) - base
    upper = np.maximum(starts, ends) - base
    gap = np.maximum(np.maximum(lower, -upper), 0.)
    far = valid & (np.linalg.norm(gap, axis=2) > radius + 1e-8)
    near = valid & ~far
    if not near.any():
        return [(a[keep], b[keep]) for a, b, keep in zip(starts, reconstructed_ends, far)]

    p, u = starts[near], directions[near]
    w = p - base
    squared = np.vecdot(u, u)
    centre = -np.vecdot(u, w) / squared
    perpendicular = w + centre[:, None] * u
    remaining = radius ** 2 - np.vecdot(perpendicular, perpendicular)
    offset = np.sqrt(np.maximum(remaining, 0.) / squared)
    roots = np.column_stack((centre - offset, centre + offset))
    roots = np.where((remaining >= 0.)[:, None], np.clip(roots, 0., 1.) + 0., 1.)
    cuts = np.column_stack((np.zeros(len(p)), roots, np.ones(len(p))))
    left, right = cuts[:, :-1], cuts[:, 1:]
    middle = p[:, None] + ((left + right) / 2)[..., None] * u[:, None] - base
    outside = (right > left) & (np.sqrt(np.vecdot(middle, middle)) >= radius - 1e-10)

    shape = (*starts.shape[:2], 3, 3)
    clipped_starts, clipped_ends = np.empty(shape), np.empty(shape)
    keep = np.zeros(shape[:-1], dtype=bool)
    clipped_starts[:, :, 0][far], clipped_ends[:, :, 0][far] = starts[far], reconstructed_ends[far]
    keep[:, :, 0] = far
    clipped_starts[near] = p[:, None] + left[..., None] * u[:, None]
    clipped_ends[near] = p[:, None] + right[..., None] * u[:, None]
    keep[near] = outside
    return [(a[mask], b[mask]) for a, b, mask in zip(clipped_starts, clipped_ends, keep)]


class _ReferenceBounds:
    """Summed-area table for conservative XY rejection of distant segments."""
    def __init__(self, starts, ends, safe_distance):
        lower = np.minimum(starts[:, :2], ends[:, :2])
        upper = np.maximum(starts[:, :2], ends[:, :2])
        self.origin = lower.min(axis=0)
        span = upper.max(axis=0) - self.origin
        self.padding = max(float(safe_distance), 1e-9)
        self.scale = max(1., np.abs(starts).max(), np.abs(ends).max())
        self.cell = max(self.padding, span.max() / 128)
        self.maximum = (span / self.cell).astype(int)
        low = ((lower - self.origin) / self.cell).astype(int)
        high = ((upper - self.origin) / self.cell).astype(int) + 1
        changes = np.zeros(tuple(self.maximum + 2), dtype=np.int32)
        np.add.at(changes, (low[:, 0], low[:, 1]), 1)
        np.add.at(changes, (high[:, 0], low[:, 1]), -1)
        np.add.at(changes, (low[:, 0], high[:, 1]), -1)
        np.add.at(changes, (high[:, 0], high[:, 1]), 1)
        mask = changes.cumsum(axis=0).cumsum(axis=1)[:-1, :-1] > 0
        self.area = np.pad(mask, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    def candidates(self, paths, coordinate_scale):
        # Relative padding covers rounding in interpolation and distance arithmetic.
        padding = self.padding + 1e-12 * max(coordinate_scale, self.scale)
        starts, ends = paths[:, :-1, :2], paths[:, 1:, :2]
        lower = (np.minimum(starts, ends) - padding - self.origin) / self.cell
        upper = (np.maximum(starts, ends) + padding - self.origin) / self.cell
        lo_x, lo_y = np.clip(lower, 0, self.maximum).astype(int).transpose(2, 0, 1)
        hi_x, hi_y = (np.clip(upper, 0, self.maximum).astype(int) + 1).transpose(2, 0, 1)
        area = self.area
        return (area[hi_x, hi_y] - area[hi_x, lo_y] - area[lo_x, hi_y] + area[lo_x, lo_y]).any(axis=1)


class _FeatureDistance:
    """Batch the old small-CPU-query formula. Keep old large-query dispatch."""
    def __init__(self, safe_distance):
        self.safe_distance = safe_distance
        self.bounds = None
        self.reference_gpu = None
        self.reference_limit = None
        self.buffers = {}
        self.calls = self.fallbacks = 0
        self.disabled = False

    def __call__(self, paths, references, prepared, base, radius, backend):
        if backend != 'gpu' or self.disabled:
            return _scene_prepared_distances(paths, references, prepared, base, radius, backend)
        ref_segments, b0, b1 = prepared
        if not len(paths) or not len(b0):
            return np.full(len(paths), np.inf)
        if self.reference_limit is None:
            self.reference_limit = max(len(ref[0]) for ref in ref_segments)
            if max(np.abs(b0).max(), np.abs(b1).max()) > 1e30:
                self.disabled = True
            else:
                self.bounds = _ReferenceBounds(b0, b1, self.safe_distance)
        coordinate_scale = np.abs(paths).max()
        # Extreme coordinates retain the original arithmetic and dispatch.
        if self.disabled or coordinate_scale > 1e30:
            return _scene_prepared_distances(paths, references, prepared, base, radius, backend)
        near = self.bounds.candidates(paths, coordinate_scale)
        result = np.full(len(paths), np.inf)
        if not near.any():
            return result
        active = paths if near.all() else paths[near]
        segments = _feature_segments(active, base, radius)
        # Large queries already used the original GPU distance formula.
        if max(len(a0) for a0, _ in segments) * self.reference_limit >= 2048:
            return _scene_prepared_distances(paths, references, prepared, base, radius, backend)
        from objective.gpu_geometry import cupy_module
        cp = cupy_module()
        try:
            squared = self._gpu_rows(segments, b0, b1, cp)
        except cp.cuda.memory.OutOfMemoryError:
            self.disabled = True
            self.fallbacks += 1
            return _scene_prepared_distances(paths, references, prepared, base, radius, backend)
        self.calls += 1
        result[near] = [0. if value < 1e-18 else float(np.sqrt(max(value, 0.))) for value in squared]
        return result

    def _gpu_rows(self, segments, b0, b1, cp):
        p = len(segments)
        width = max(1, max((len(a0) for a0,_ in segments), default=0))
        key = (p, width)
        if self.reference_gpu is None:
            self.reference_gpu = cp.asarray(np.column_stack((b0,b1)), dtype=cp.float64)
        if key not in self.buffers:
            shape = (p, 1 + 6 * width)
            self.buffers[key] = (np.empty(shape), cp.empty(shape, dtype=cp.float64),
                                 cp.empty(p, dtype=cp.float64))
        packed, device_input, output = self.buffers[key]
        packed_segments = packed[:, 1:].reshape(p, width, 6)
        for i, (a0, a1) in enumerate(segments):
            count = len(a0)
            packed[i, 0] = count
            packed_segments[i, :count, :3] = a0
            packed_segments[i, :count, 3:] = a1
        device_input.set(packed)
        _feature_kernel(cp.cuda.runtime.getDevice())((p,), (128,),
            (device_input, np.int32(width), self.reference_gpu, np.int32(len(b0)), output))
        return output.get()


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
    terminal_mask = _terminal_mask_builder(terrain_map, settings, tasks)
    surface = _SurfaceCache(terrain_map)
    distance_query = _FeatureDistance(settings['safe_distance'])
    quantile_index = (2 * count) * .1
    lower_index = int(quantile_index)
    weight = quantile_index - lower_index

    def tenth_percentile(margins):
        # Same linear interpolation as NumPy's default quantile method.
        ordered = np.partition(margins, (lower_index, lower_index + 1, -1), axis=1)
        low, high = ordered[:, lower_index], ordered[:, lower_index + 1]
        gap = high - low
        result = low + gap * weight if weight < .5 else high - gap * (1. - weight)
        return np.where(np.isnan(ordered[:, -1]), np.nan, result)

    def features(candidates, reference, _return_details=False):
        nonlocal prepared_refs
        from terrain import sample_height
        rows, ref = np.asarray(candidates), np.asarray(reference)
        if (rows.dtype.kind not in 'iuf' or rows.ndim != 2 or rows.shape[1] != 3 * count
                or ref.dtype.kind not in 'iuf' or ref.shape != (3 * count,)
                or not np.isfinite(rows).all() or not np.isfinite(ref).all()):
            raise ValueError('Leg features require finite real (n, 3*K) genes and reference')
        if zero or not len(rows):
            empty = np.zeros((len(rows), 12))
            return (empty, None) if _return_details else empty
        paths = _decode_paths(rows, start, end, count)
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
            terminal = terminal_mask(flat)
            if tasks is not None and len(tasks):
                stats['scene_terrain_samples'] += len(tasks)
                height_queries += 1  # Existing terminal metadata query uses CPU.
            if terminal.any():
                surface_values, surface_inside = surface(flat[terminal, :2])
                stats['scene_terrain_samples'] += int(terminal.sum())
                height_queries += 1
                checked[terminal] = flat[terminal, 2] - surface_values
                required[terminal] = 0.
                valid[terminal] &= surface_inside & np.isfinite(surface_values)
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
                exact = distance_query(paths, refs, prepared_refs, base,
                    settings['base_exemption_radius'], backend)
                distances = np.clip(exact / settings['safe_distance'], 0., 1.)
            gpu_h = 0 if state is None else state.get('height_calls', 0) - old_gpu_h
            gpu_d = 0 if state is None else state.get('distance_calls', 0) - old_gpu_d
            stats['scene_gpu_height_calls'] += gpu_h
            stats['scene_cpu_height_calls'] += height_queries - gpu_h
            stats['scene_gpu_distance_calls'] += gpu_d
            stats['scene_cpu_distance_calls'] += queries - gpu_d
            stats['scene_distance_queries'] += queries
        x, y, z = (paths[:, 1:] - paths[:, :-1]).transpose(2, 0, 1)
        horizontal_squared = x * x + y * y
        lengths = np.sqrt(horizontal_squared + z * z)
        moving = lengths > 1e-12
        climbs = np.abs(np.arctan2(z, np.sqrt(horizontal_squared)))
        climbs = np.where(moving, climbs / settings['climb_reference_angle'], 0.)
        turning = moving[:, :-1] & moving[:, 1:]
        dot = (x[:, :-1] * x[:, 1:] + y[:, :-1] * y[:, 1:]) + z[:, :-1] * z[:, 1:]
        cosine = dot / np.maximum(lengths[:, :-1] * lengths[:, 1:], 1e-24)
        turns = np.where(turning, np.arccos(np.clip(cosine, -1., 1.)) / settings['turn_reference_angle'], 0.)
        result = np.column_stack((margin.min(axis=1), tenth_percentile(margin),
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
    features.fast_surface_cache = surface
    features.fast_distance = distance_query
    return features

