"""Leg-local exact objective cache; optimizer requests still consume FE budget."""
import numpy as np


class EvaluationCache:
    def __init__(self, objective, recent_feasible, enabled):
        self.objective=objective
        self.recent=recent_feasible
        self.enabled=bool(enabled)
        self.cache={}
        self.stats=dict(requests=0,actual_evaluations=0,cache_hits=0)

    def __call__(self, position):
        return float(self.evaluate_batch(np.asarray(position,dtype=float)[None])[0])

    def evaluate_batch(self, positions):
        rows=np.asarray(positions,dtype=float)
        if rows.ndim!=2 or not np.isfinite(rows).all():raise ValueError('Expected finite candidate rows')
        self.stats['requests']+=len(rows)
        if not len(rows):return np.empty(0)
        keys=[row.tobytes() for row in rows]
        if not self.enabled:
            values=np.asarray(self.objective.evaluate_batch(rows))
            self.stats['actual_evaluations']+=len(rows)
            return values
        misses={}
        for key,row in zip(keys,rows):
            if key not in self.cache:misses.setdefault(key,row.copy())
        if misses:
            values=np.asarray(self.objective.evaluate_batch(np.asarray(list(misses.values()))))
            self.stats['actual_evaluations']+=len(misses)
            if values.shape!=(len(misses),) or not np.isfinite(values).all():
                raise ValueError('Invalid cached objective values')
            entries={key:(float(value),bool(self.recent[key])) for key,value in zip(misses,values)}
            self.cache.update(entries)
        self.stats['cache_hits']+=len(rows)-len(misses)
        self.recent.clear()
        self.recent.update({key:self.cache[key][1] for key in keys})
        return np.array([self.cache[key][0] for key in keys])
