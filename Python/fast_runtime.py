"""Opt-in implementation acceleration; no search/learning rules are changed.

Use a separate process for each simultaneous run. Patches are scoped and
restored even after exceptions. The normal main.py/run_batch.py stay untouched.
"""
from contextlib import contextmanager
from threading import Lock
import numpy as np
from objective.gpu_leg import GpuLegEvaluator as _OriginalEvaluator
from objective.gpu_geometry import _session

_lock = Lock()


class PackedLegEvaluator(_OriginalEvaluator):
    """Run identical kernels, returning scores+metrics with one pinned copy."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._packed_output = self.cp.empty(self.capacity*9, dtype=self.cp.float64)
        self.scores = self._packed_output[:self.capacity]
        self.components = self._packed_output[self.capacity:].reshape(self.capacity, 8)
        self._host_owner = self.cp.cuda.alloc_pinned_memory(self.capacity*9*8)
        self._host = np.frombuffer(self._host_owner, dtype=np.float64, count=self.capacity*9)

    def _evaluate(self, paths, include_metrics=False):
        cp, p = self.cp, len(paths)
        self.paths[:p].set(np.ascontiguousarray(paths, dtype=np.float64))
        state = _session.get()
        if p not in self._graphs:
            try:
                self._graphs[p] = self._capture_graph(p)
            except (cp.cuda.runtime.CUDARuntimeError, cp.cuda.memory.OutOfMemoryError) as error:
                if not isinstance(error, cp.cuda.memory.OutOfMemoryError) and not 900 <= error.status <= 908:
                    raise
                self._graphs[p] = None
                if state is not None:
                    state['cuda_graph_fallbacks'] = state.get('cuda_graph_fallbacks', 0)+1
            else:
                if state is not None:
                    state['cuda_graph_captures'] = state.get('cuda_graph_captures', 0)+1
        captured = self._graphs[p]
        if captured is None:
            self._execute(p)
        else:
            captured[0].launch()
            if state is not None:
                state['cuda_graph_launches'] = state.get('cuda_graph_launches', 0)+1
        count = self.capacity+8*p if include_metrics else p
        self._packed_output[:count].get(out=self._host[:count], blocking=False)
        cp.cuda.get_current_stream().synchronize()
        result = self._host[:p].copy()
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite GPU fitness or maximum_length sampling capacity exceeded.')
        if state is not None:
            key = 'batch_fitness_calls' if p > 1 else 'single_fitness_calls'
            state[key] = state.get(key, 0)+1
            state['resident_fitness_candidates'] = state.get('resident_fitness_candidates', 0)+p
            state['maximum_fitness_batch'] = max(state.get('maximum_fitness_batch', 0), p)
            state['fast_output_transfers'] = state.get('fast_output_transfers', 0)+1
        return (result, self._host[self.capacity:self.capacity+8*p].reshape(p,8).copy()) if include_metrics else result


@contextmanager
def accelerated_runtime():
    """Opt in for one process; never call concurrently from threads."""
    if not _lock.acquire(blocking=False):
        raise RuntimeError('Fast runtime already active in this process; use separate processes')
    try:
        import importlib
        planner = importlib.import_module('path_planning.planning')
        gpu = importlib.import_module('objective.gpu_leg')
        from path_planning.fast_scene_features import make_leg_scene_features
        old_features, old_evaluator = planner.make_leg_scene_features, gpu.GpuLegEvaluator
        try:
            planner.make_leg_scene_features = make_leg_scene_features
            gpu.GpuLegEvaluator = PackedLegEvaluator
            yield
        finally:
            planner.make_leg_scene_features = old_features
            gpu.GpuLegEvaluator = old_evaluator
    finally:
        _lock.release()
