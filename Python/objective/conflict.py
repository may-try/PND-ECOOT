"""Exact 3D segment separation, with the documented base-sphere clipping."""
import numpy as np
from .metrics import _path


def _clip_near_segments(path, base, radius):
    starts, ends = [], []
    for p, end in zip(path[:-1], path[1:]):
        u = end - p
        a = float(u @ u)
        if a < 1e-24:
            continue
        w = p - base
        cuts = [0., 1.]
        # Closest point to the sphere centre avoids cancellation in B²-4AC.
        centre_t = -float(u @ w) / a
        perpendicular = w + centre_t * u
        remaining = radius ** 2 - float(perpendicular @ perpendicular)
        if radius > 0 and remaining >= 0:
            offset = np.sqrt(remaining / a)
            cuts.extend(t for t in (centre_t-offset, centre_t+offset) if 0 < t < 1)
        cuts = np.unique(cuts)
        for left, right in zip(cuts[:-1], cuts[1:]):
            if radius <= 0 or np.linalg.norm(p + ((left + right) / 2) * u - base) >= radius - 1e-10:
                starts.append(p + left * u)
                ends.append(p + right * u)
    return np.asarray(starts).reshape(-1, 3), np.asarray(ends).reshape(-1, 3)


def _outside_segments(path, base, radius):
    """Batch segments whose boxes are outside the sphere; exact clip near it."""
    if len(path) < 2:
        return np.empty((0, 3)), np.empty((0, 3))
    starts = path[:-1]
    direction = path[1:] - starts
    squared = np.sum(direction * direction, axis=1)
    valid = squared >= 1e-24
    # Preserve the scalar dot at its original degeneracy threshold.
    borderline = (squared > 0.5e-24) & (squared < 2e-24)
    for i in np.flatnonzero(borderline):
        valid[i] = float(direction[i] @ direction[i]) >= 1e-24
    if radius <= 0:
        return starts[valid].copy(), (starts + direction)[valid]
    lower = np.minimum(starts, path[1:]) - base
    upper = np.maximum(starts, path[1:]) - base
    gap = np.maximum(np.maximum(lower, -upper), 0.)
    far = valid & (np.linalg.norm(gap, axis=1) > radius + 1e-8)
    if np.all(far | ~valid):
        return starts[valid].copy(), (starts + direction)[valid]
    # At most three fragments per segment. Stable row order matches old loops.
    out_start = np.empty((len(starts), 3, 3))
    out_end = np.empty_like(out_start)
    keep = np.zeros((len(starts), 3), dtype=bool)
    out_start[far, 0] = starts[far]
    out_end[far, 0] = (starts + direction)[far]
    keep[far, 0] = True
    for i in np.flatnonzero(valid & ~far):
        a, b = _clip_near_segments(path[i:i + 2], base, radius)
        out_start[i, :len(a)], out_end[i, :len(b)] = a, b
        keep[i, :len(a)] = True
    return out_start[keep], out_end[keep]


def minimum_segment_distance(path_a, path_b, base_position, exemption_radius, compute_backend="cpu"):
    if compute_backend not in ("cpu", "gpu"):
        raise ValueError('compute_backend must be "cpu" or "gpu".')
    a0, a1 = _outside_segments(_path(path_a), np.asarray(base_position), exemption_radius)
    b0, b1 = _outside_segments(_path(path_b), np.asarray(base_position), exemption_radius)
    if not len(a0) or not len(b0):
        return float('inf')
    # Small batches use NumPy; independent segment pairs use a fused GPU kernel.
    if compute_backend == 'gpu' and len(a0) * len(b0) >= 2048:
        from .gpu_geometry import gpu_minimum_squared
        best = gpu_minimum_squared(a0, a1, b0, b1)
        return 0. if best < 1e-18 else float(np.sqrt(max(best, 0)))
    best = float('inf')
    tiny = np.finfo(float).tiny
    # Both axes are chunked so long dense PCHIP routes cannot allocate O(K²).
    for first in range(0, len(a0), 64):
        p = a0[first:first + 64, None, :]
        u = (a1 - a0)[first:first + 64, None, :]
        for second in range(0, len(b0), 256):
            q = b0[None, second:second + 256, :]
            v = (b1 - b0)[None, second:second + 256, :]
            w = p - q
            cross_uv = np.cross(u, v)
            denominator = np.sum(cross_uv ** 2, axis=2)
            # |u×v|² avoids cancellation of (u·u)(v·v)-(u·v)².
            # Only truly parallel vectors use endpoint projections.
            nonparallel = denominator > tiny
            safe_denominator = np.where(nonparallel, denominator, 1.)
            s = np.sum(np.cross(v, w)*cross_uv,axis=2)/safe_denominator
            t = np.sum(np.cross(u, w)*cross_uv,axis=2)/safe_denominator
            interior = nonparallel & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
            safe_s, safe_t = np.where(interior,s,0.), np.where(interior,t,0.)
            squared = np.sum((w+safe_s[...,None]*u-safe_t[...,None]*v)**2,axis=2)
            squared[~interior] = np.inf
            for offset, direction in ((w,v), (w+u,v), (-w,u), (-w+v,u)):
                ratio = np.clip(np.sum(offset*direction,axis=2)/np.maximum(np.sum(direction**2,axis=2),tiny),0,1)
                squared = np.minimum(squared,np.sum((offset-ratio[...,None]*direction)**2,axis=2))
            best = min(best, float(squared.min()))
            if best < 1e-18:
                return 0.
    return float(np.sqrt(max(best, 0)))


def conflict_cost(paths, base_position, settings):
    cost, minimum, pairs = 0., float('inf'), 0
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            distance = minimum_segment_distance(paths[i], paths[j], base_position, settings['base_exemption_radius'], settings.get('compute_backend', 'cpu'))
            minimum = min(minimum, distance)
            cost += max(0., 1-distance/settings['safe_distance'])**2
            pairs += 1
    return float(cost), float(minimum), pairs
