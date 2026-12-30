"""ESC_PairNet: three ESC proposals, one selected evaluation per individual.

Keep ESC's synchronous generation, role formulas and strict greedy acceptance.
One online classifier selects proposals; no retries or surrogate fitness values.
Feature context: normalized PairNet geometry plus calm/conform/panic/late one-hot.
Training and selection use a cloned RNG, independent of proposal generation.
Unbounded runs use N*(iterations+1) objective evaluations, just like ESC.
"""
from copy import deepcopy
import numpy as np
from .common import evaluate_rows
from .ESC import adaptive_levy_weight
from .networks import Archive, PairNetwork


def ESC_PairNet(population_size, iterations, lower_bound, upper_bound, evaluate,
                initial_position, rng, convergence, diagnostics):
    dimension = lower_bound.size
    span = upper_bound - lower_bound
    feature_size = 2 * dimension + 8
    network_rng = deepcopy(rng)
    network = PairNetwork(feature_size, min(32, max(12, dimension)), network_rng)
    network_rng = deepcopy(network_rng)
    archive = Archive(feature_size)
    diagnostics.update(mode='esc_pairnet', candidate_count=3, network_count=1,
        feature_size=feature_size, network_selection_count=0, random_selection_count=0,
        selected_candidates=0, selected_improvements=0, training_events=0,
        accuracy=np.full(iterations, np.nan))
    try:
        population = lower_bound + rng.random((population_size, dimension)) * span
        if initial_position is not None:
            population[0] = initial_position
        fitness = evaluate_rows(population, evaluate)
        indices = np.argsort(fitness, kind='stable')
        population, fitness = population[indices], fitness[indices]
        elite_size = 5
        best_solutions = population[:elite_size].copy()
        convergence.append(float(fitness[0]))
        calm_count = int(np.floor(.15 * population_size + .5))
        conform_count = int(np.floor(.35 * population_size + .5))
        for iteration in range(iterations):
            panic_index = np.cos(np.pi / 2 * iteration / (3 * iterations))
            indices = np.argsort(fitness, kind='stable')
            population, fitness = population[indices], fitness[indices]
            metric, trained = network.update(archive, iteration + 1, network_rng)
            diagnostics['accuracy'][iteration] = metric
            diagnostics['training_events'] += trained
            population_new = np.empty_like(population)
            chosen_features = np.empty((population_size, feature_size))
            chosen_by_network = np.empty(population_size, dtype=bool)
            # All proposals use the SAME pre-update generation and elite pool.
            # No evaluations or training occur in this candidate-selection loop.
            for i in range(population_size):
                candidates = np.vstack([_make_candidate(population, best_solutions,
                    i, calm_count, conform_count, iteration, iterations, panic_index,
                    lower_bound, upper_bound, rng) for _ in range(3)])
                role = (3 if iteration / iterations > .5 else
                    0 if i < calm_count else 1 if i < calm_count + conform_count else 2)
                features = _features(candidates, population[i], population[0],
                    lower_bound, span, iteration / iterations, role)
                selected, by_network = network.select(features, archive, metric, network_rng)
                population_new[i] = candidates[selected]
                chosen_features[i] = features[selected]
                chosen_by_network[i] = by_network
            fitness_new = _evaluate_selected(population_new, fitness, chosen_features,
                chosen_by_network, evaluate, archive, diagnostics)
            improved = fitness_new < fitness
            population[improved], fitness[improved] = population_new[improved], fitness_new[improved]
            indices = np.argsort(fitness, kind='stable')
            population, fitness = population[indices], fitness[indices]
            best_solutions = population[:elite_size].copy()
            convergence.append(float(fitness[0]))
    finally:
        finite = diagnostics['accuracy'][np.isfinite(diagnostics['accuracy'])]
        diagnostics['mean_validation_accuracy'] = float(finite.mean()) if len(finite) else np.nan
        diagnostics['archive_count'] = archive.count
        diagnostics['selected_improvement_rate'] = (diagnostics['selected_improvements'] /
            max(1, diagnostics['selected_candidates']))


def _evaluate_selected(positions, old_fitness, features, flags, evaluate, archive, diagnostics):
    def record(index, value):
        improved = value < old_fitness[index]
        archive.add(features[index], float(improved))
        diagnostics['selected_candidates'] += 1
        diagnostics['selected_improvements'] += int(improved)
        key = 'network_selection_count' if flags[index] else 'random_selection_count'
        diagnostics[key] += 1

    if getattr(evaluate, 'evaluate_batch', None) is None:
        values = []
        for index, position in enumerate(positions):
            value = evaluate(position)
            record(index, value)
            values.append(value)
        return np.asarray(values)

    # Restrict the batch before dispatch so successful budget-prefix results
    # remain available for correct labels. Never reevaluate a partial batch.
    allowed = len(positions)
    state = getattr(evaluate, 'evaluation_state', None)
    if state is not None:
        count, budget = state()
        if budget != np.inf:
            allowed = min(allowed, max(0, int(budget - count)))
    values = evaluate_rows(positions[:allowed], evaluate) if allowed else np.empty(0)
    for index, value in enumerate(values):
        record(index, value)
    if allowed < len(positions):
        # Runtime import avoids the optimizer's algorithm-registration cycle.
        from .optimize import EvaluationBudgetReached
        raise EvaluationBudgetReached
    return values


def _features(candidates, reference, best, lower_bound, span, progress, role):
    candidate_norm = (candidates - lower_bound) / span
    reference_norm, best_norm = (reference - lower_bound) / span, (best - lower_bound) / span
    delta_reference, delta_best = candidate_norm - reference_norm, candidate_norm - best_norm
    guide = best_norm - reference_norm
    step_norm = np.linalg.norm(delta_reference, axis=1)
    best_distance = np.linalg.norm(delta_best, axis=1)
    alignment = np.sum(delta_reference * guide, axis=1) / np.maximum(
        step_norm * np.linalg.norm(guide), 1e-12)
    context = np.zeros((len(candidates), 4))
    context[:, role] = 1.
    scale = np.sqrt(candidates.shape[1])
    features = np.column_stack((delta_reference, delta_best,
        np.full(len(candidates), progress), step_norm / scale, best_distance / scale,
        alignment, context))
    features[~np.isfinite(features)] = 0.
    return features


def _make_candidate(population, best_solutions, i, calm_count, conform_count,
                    iteration, iterations, panic_index, lower_bound, upper_bound, rng):
    # Literal ESC formula, including the original random-draw order.
    dimension = lower_bound.size
    population_size = len(population)
    elite_size = 5
    weight = lambda: adaptive_levy_weight(dimension, iteration, iterations, rng)
    if iteration / iterations <= .5:
        calm = population[:calm_count]
        conform = population[calm_count:calm_count + conform_count]
        panic = population[calm_count + conform_count:]
        calm_center = calm.mean(axis=0)
        panic_individual = panic[rng.integers(len(panic))]
        mask1 = rng.random(dimension) > .5
        if i < calm_count:
            random_position = calm.min(axis=0) + rng.random(dimension) * np.ptp(calm, axis=0)
            weight1 = weight()
            candidate = population[i] + mask1 * (
                weight1 * (calm_center - population[i]) + random_position
                - population[i] + rng.normal(size=dimension) / 50) * panic_index
        elif i < calm_count + conform_count:
            random_position = conform.min(axis=0) + rng.random(dimension) * np.ptp(conform, axis=0)
            weight1, weight2 = weight(), weight()
            mask2 = rng.random(dimension) > .5
            candidate = population[i] + mask1 * (
                weight1 * (calm_center - population[i])
                + mask2 * weight2 * (panic_individual - population[i])
                + (random_position - population[i] + rng.normal(size=dimension) / 50) * panic_index)
        else:
            elite = best_solutions[rng.integers(elite_size)]
            random_individual = population[rng.integers(population_size)]
            weight1, weight2 = weight(), weight()
            mask2 = rng.random(dimension) > .5
            random_position = elite + weight1 * (random_individual - elite)
            candidate = population[i] + mask1 * (
                weight1 * (elite - population[i])
                + mask2 * weight2 * (random_individual - population[i])
                + (random_position - population[i] + rng.normal(size=dimension) / 50) * panic_index)
    else:
        elite = best_solutions[rng.integers(elite_size)]
        random_individual = population[rng.integers(population_size)]
        weight1, weight2 = weight(), weight()
        mask1, mask2 = rng.random(dimension) > .5, rng.random(dimension) > .5
        candidate = population[i] + mask1 * (
            weight1 * (elite - population[i]) + mask2 * weight2 * (random_individual - population[i]))
    return np.clip(candidate, lower_bound, upper_bound)
