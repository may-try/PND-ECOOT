"""Validated public optimizer contract; objective inputs are always (dimension,)."""

from time import perf_counter

import numpy as np

from .COOT import COOT
from .ECOOT import ECOOT
from .ESC import ESC
from .ESC_PairNet import ESC_PairNet
from .GLO import GLO
from .PairNet_dual import PairNet_dual
from .PairNet_dual_batch import PairNet_dual_batch
from .PairNet_dual_batch_task_marginal import PairNet_dual_batch_task_marginal
from .PairNet_dual_value_gate_explore import PairNet_dual_value_gate_explore


_ALGORITHMS = {
    "COOT": COOT,
    "ECOOT": ECOOT,
    "ESC": ESC,
    "ESC_PairNet": ESC_PairNet,
    "GLO": GLO,
    "PairNet_dual": PairNet_dual,
    "PairNet_dual_batch": PairNet_dual_batch,
    "PairNet_dual_batch_task_marginal": PairNet_dual_batch_task_marginal,
    "PairNet_dual_value_gate_explore": PairNet_dual_value_gate_explore,
}
ALGORITHM_NAMES = tuple(_ALGORITHMS)


class EvaluationBudgetReached(Exception):
    """Internal control signal raised before exceeding the evaluation budget."""


def _integer_option(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        valid = np.isfinite(value) and value == int(value) and value >= minimum
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def optimize(algorithm_name, objective_fcn, lower_bound, upper_bound, options,
             initial_position=None, rng=None):
    """Minimize a finite scalar objective inside finite vector bounds.

    ``options`` requires population_size >= 8, iterations >= 1, and a positive
    integer max_evaluations (or infinity). ``initial_position`` seeds the first
    initial individual. Pass ``numpy.random.Generator`` to reproduce Python runs.
    Evaluation history is the running minimum after every completed evaluation;
    convergence contains only completed algorithm iterations on a budget stop.
    ESC/GLO count updates as iterations; ECOOT/PairNet include initialization.
    """
    if algorithm_name not in ALGORITHM_NAMES:
        raise ValueError(f"Unsupported algorithm: {algorithm_name}")
    if not callable(objective_fcn):
        raise TypeError("objective_fcn must be callable")
    if (np.asarray(lower_bound).dtype.kind not in "iuf"
            or np.asarray(upper_bound).dtype.kind not in "iuf"):
        raise ValueError("Bounds must contain real numeric values")
    lower_bound = np.asarray(lower_bound, dtype=float)
    upper_bound = np.asarray(upper_bound, dtype=float)
    if lower_bound.ndim != 1 or upper_bound.ndim != 1 or lower_bound.size == 0:
        raise ValueError("Bounds must be nonempty one-dimensional vectors")
    if lower_bound.shape != upper_bound.shape or not (
        np.all(np.isfinite(lower_bound)) and np.all(np.isfinite(upper_bound))
        and np.all(upper_bound > lower_bound)
    ):
        raise ValueError("Bounds must be finite, equal length, and upper > lower")
    # Own the input arrays: callers and objective functions cannot mutate bounds.
    lower_bound, upper_bound = lower_bound.copy(), upper_bound.copy()
    population_size = _integer_option(options["population_size"], "population_size", 8)
    iterations = _integer_option(options["iterations"], "iterations", 1)
    max_evaluations = options["max_evaluations"]
    if isinstance(max_evaluations, (bool, np.bool_)):
        raise ValueError("max_evaluations must be a positive integer or infinity")
    if not np.isscalar(max_evaluations) or not isinstance(max_evaluations, (int, float, np.number)):
        raise ValueError("max_evaluations must be a positive integer or infinity")
    if max_evaluations != np.inf:
        max_evaluations = _integer_option(max_evaluations, "max_evaluations", 1)
    if initial_position is not None:
        if np.asarray(initial_position).dtype.kind not in "iuf":
            raise ValueError("Initial position must contain real numeric values")
        initial_position = np.asarray(initial_position, dtype=float)
        if initial_position.shape != lower_bound.shape or not (
            np.all(np.isfinite(initial_position))
            and np.all(initial_position >= lower_bound)
            and np.all(initial_position <= upper_bound)
        ):
            raise ValueError("Initial position must be finite, one-dimensional, and within bounds")
        initial_position = initial_position.copy()
    if rng is None:
        rng = np.random.default_rng()
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be numpy.random.Generator")

    best_position, best_fitness = None, np.inf
    evaluation_history = []
    convergence = []
    diagnostics = {}
    stopped_by_budget = False
    clock_start = perf_counter()

    def evaluate(position):
        nonlocal best_position, best_fitness
        if len(evaluation_history) >= max_evaluations:
            raise EvaluationBudgetReached
        position = np.asarray(position, dtype=float)
        if position.shape != lower_bound.shape or not (
            np.all(np.isfinite(position))
            and np.all(position >= lower_bound - 1e-10)
            and np.all(position <= upper_bound + 1e-10)
        ):
            raise ValueError("Algorithm generated an invalid/out-of-bound candidate")
        # A private copy protects the search population against caller mutation.
        value = objective_fcn(position.copy())
        scalar = np.asarray(value)
        if (scalar.ndim != 0 or scalar.dtype.kind not in "iuf"
                or not np.isfinite(scalar.item())):
            raise ValueError("Objective must return one finite real numeric scalar")
        value = float(scalar)
        if value < best_fitness:
            best_fitness, best_position = value, position.copy()
        evaluation_history.append(best_fitness)
        return value

    # GLO batches exploration only when the entire stage fits the budget.
    evaluate.evaluation_state = lambda: (len(evaluation_history), max_evaluations)

    # Only explicitly declared pure objective batches may use this path.
    # Stateful/scalar external objectives retain their original call sequence.
    batch_fcn = getattr(objective_fcn, 'evaluate_batch', None)
    if batch_fcn is not None:
        if not callable(batch_fcn):
            raise TypeError('objective_fcn.evaluate_batch must be callable')

        def evaluate_batch(positions):
            nonlocal best_position, best_fitness
            rows = np.asarray(positions)
            if rows.dtype.kind not in 'iuf' or rows.ndim != 2 or rows.shape[1] != lower_bound.size:
                raise ValueError('Batch positions must be real (P, dimension) arrays')
            remaining = max_evaluations-len(evaluation_history)
            allowed = len(rows) if remaining == np.inf else min(len(rows), int(remaining))
            if not allowed and len(rows):
                raise EvaluationBudgetReached
            if not len(rows):
                return np.empty(0)
            rows = np.asarray(rows[:allowed], dtype=float)
            valid = (np.isfinite(rows).all(axis=1) &
                     (rows >= lower_bound-1e-10).all(axis=1) &
                     (rows <= upper_bound+1e-10).all(axis=1))
            invalid = np.flatnonzero(~valid)
            take = int(invalid[0]) if len(invalid) else allowed
            if take:
                values = np.asarray(batch_fcn(rows[:take].copy()))
                if values.shape != (take,) or values.dtype.kind not in 'iuf':
                    raise ValueError('Batch objective must return finite real (P,) values')
                for position, value in zip(rows[:take], values):
                    if not np.isfinite(value):
                        raise ValueError('Objective must return one finite real numeric scalar')
                    value = float(value)
                    if value < best_fitness:
                        best_fitness, best_position = value, position.copy()
                    evaluation_history.append(best_fitness)
            else:
                values = np.empty(0)
            if len(invalid):
                raise ValueError('Algorithm generated an invalid/out-of-bound candidate')
            if allowed < len(positions):
                raise EvaluationBudgetReached
            return values.astype(float, copy=False)

        evaluate.evaluate_batch = evaluate_batch

    # Scene callbacks are optional; legacy algorithms do not read this attribute.
    scene_fcn = getattr(objective_fcn, 'scene_features', None)
    if scene_fcn is not None:
        if not callable(scene_fcn):
            raise TypeError('objective_fcn.scene_features must be callable')
        evaluate.scene_features = scene_fcn

    if algorithm_name == "PairNet_dual_value_gate_explore":
        callback = getattr(objective_fcn, "evaluated_feasibility", None)
        if not callable(callback):
            raise ValueError(f"{algorithm_name} requires objective.evaluated_feasibility")
        evaluate.evaluated_feasibility = callback
        context = getattr(objective_fcn, "path_search_context", None)
        if context is None:
            raise ValueError(f"{algorithm_name} is path-only; path_search_context required")
        evaluate.path_search_context = context

    if algorithm_name == "PairNet_dual_batch_task_marginal":
        context = getattr(objective_fcn, "task_search_context", None)
        if context is None:
            raise ValueError(f"{algorithm_name} is task-only; task_search_context required")
        evaluate.task_search_context = context

    try:
        _ALGORITHMS[algorithm_name](
            population_size, iterations, lower_bound, upper_bound, evaluate,
            initial_position, rng, convergence, diagnostics)
    except EvaluationBudgetReached:
        stopped_by_budget = True
    if best_position is None:
        raise RuntimeError("No candidate was evaluated")
    return {
        "algorithm_name": algorithm_name,
        "best_position": best_position, "best_fitness": best_fitness,
        "convergence": np.asarray(convergence, dtype=float),
        "evaluation_history": np.asarray(evaluation_history, dtype=float),
        "evaluation_indices": np.arange(1, len(evaluation_history) + 1),
        "evaluations": len(evaluation_history),
        "elapsed_seconds": perf_counter() - clock_start,
        "stopped_by_budget": stopped_by_budget, "diagnostics": diagnostics,
    }
