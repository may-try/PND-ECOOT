"""Document equations (1)–(20), with explicit task-surface approach context."""
from .metrics import angle_cost, curvature_cost, path_metrics, terminal_segments
from .conflict import minimum_segment_distance, conflict_cost
from .functions import leg, task, final

__all__ = ['angle_cost', 'curvature_cost', 'path_metrics', 'terminal_segments',
           'minimum_segment_distance', 'conflict_cost', 'leg', 'task', 'final']
