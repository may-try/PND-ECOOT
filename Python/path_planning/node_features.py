"""Node-ordered geometry, local safety and known objective context for path nets."""
from functools import lru_cache

import numpy as np


def make_node_pair_features(base, start_position, end_position, count, grid_resolution, *, zero=False):
    if not callable(getattr(base, 'with_details', None)) or getattr(base, 'is_zero', False):
        raise ValueError('Node features require real path features with geometry details')
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('count must be a positive integer')
    start, end = np.asarray(start_position, dtype=float).copy(), np.asarray(end_position, dtype=float).copy()
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (start, end)):
        raise ValueError('Node endpoints must be finite 3-vectors')
    if not np.isfinite(grid_resolution) or grid_resolution <= 0:
        raise ValueError('grid_resolution must be finite and positive')
    scale = max(float(np.linalg.norm(end-start)), float(grid_resolution))
    dimension = 3*count
    dimension_scale = np.sqrt(dimension)
    width = 2*dimension+4+12+dimension+2*(2*count+1)+1

    from .planning import decode

    @lru_cache(maxsize=128)
    def node_coordinates(key):
        genes = np.frombuffer(key, dtype=float)
        return ((decode(genes, start, end, count)[1:-1] - start) / scale).ravel()

    def features(candidates, reference, *, best, lower_bound, span, progress, comparison_fitness):
        from algorithm.internal.path_support import build_basic_pair_features
        rows, ref, optimum = np.asarray(candidates), np.asarray(reference), np.asarray(best)
        if (rows.dtype.kind not in 'iuf' or rows.ndim != 2 or rows.shape[1] != dimension or
                any(p.dtype.kind not in 'iuf' or p.shape != (dimension,) or not np.isfinite(p).all()
                    for p in (ref,optimum)) or not np.isfinite(rows).all()):
            raise ValueError('Node features require finite real candidate/reference/best genes')
        score = np.asarray(comparison_fitness)
        if score.ndim != 0 or score.dtype.kind not in 'iuf' or not np.isfinite(score):
            raise ValueError('Comparison fitness must be an already-known finite real scalar')
        if not np.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError('Progress must be finite and in [0,1]')
        if not len(rows):return np.empty((0,width))
        summaries, details = base.with_details(rows, ref)
        if zero:
            generic = build_basic_pair_features(rows,ref,optimum,lower_bound,span,progress)
            return np.column_stack((generic,summaries,np.zeros((len(rows),width-(2*dimension+4+12)))))
        paths = details['paths']
        coordinates = ((paths[:,1:-1]-start)/scale).reshape(len(rows),dimension)
        current = node_coordinates(np.asarray(ref, dtype=float).tobytes())
        global_best = node_coordinates(np.asarray(optimum, dtype=float).tobytes())
        if not np.isfinite(coordinates).all() or not np.isfinite(current).all() or not np.isfinite(global_best).all():
            raise ValueError('Decoded node coordinates must be finite')
        delta, delta_best = coordinates-current, coordinates-global_best
        guide = global_best-current
        steps, distances = np.linalg.norm(delta,axis=1), np.linalg.norm(delta_best,axis=1)
        alignment = np.sum(delta*guide,axis=1)/np.maximum(steps*np.linalg.norm(guide),1e-12)
        generic = np.column_stack((delta,delta_best,np.full(len(rows),progress),
            steps/dimension_scale,distances/dimension_scale,alignment))
        value = float(score)
        log_scale = np.log1p(abs(value))
        context = np.sign(value) * log_scale / (1 + log_scale)
        return np.column_stack((generic,summaries,coordinates,details['margin'],
                                details['valid'].astype(float),np.full(len(rows),context)))

    features.width = width
    features.complete_pair_features = True
    features.is_zero = bool(zero)
    features.stats = base.stats
    features.base = base
    return features
