"""PairNet_dual_batch: batch follower scoring with original sequential moves.

Candidates, unconditional acceptance, archive order, network training, leader
updates, population re-evaluation and quadratic interpolation follow the original.
The batch protocol is for pure objectives with identical pointwise batch scores.
Scalar objectives and stages that cannot fit the remaining budget use the original
loop. No greedy retries or iteration snapshots are introduced.
"""
from copy import deepcopy, copy
import numpy as np
from .common import (bound_position, evaluate_rows, latin_hypercube, quadratic_interpolation,
    update_best)
from .networks import (Archive, PairNetwork)


def PairNet_dual_batch(population_size, iterations, lower_bound, upper_bound, evaluate, initial_position,
    rng, convergence, diagnostics):
    """Run this version directly; evaluate(position) returns a scalar.
    Update the supplied convergence list and diagnostics dictionary.
    Validation, evaluation budget and returned best are handled by optimize."""
    dimension = lower_bound.size
    span = upper_bound - lower_bound
    leader_count = min(population_size - 1, max(1, int(np.ceil(0.1 * population_size))))
    follower_count = population_size - leader_count
    # Clone auxiliary RNG streams; never advance the search RNG for training.
    network_initialization_rng = deepcopy(rng)
    hidden_size = min(32, max(12, dimension))
    feature_size = 2 * dimension + 4
    follower_network = PairNetwork(feature_size, hidden_size, network_initialization_rng)
    follower_rng = deepcopy(network_initialization_rng)
    leader_network = PairNetwork(feature_size, hidden_size, network_initialization_rng)
    leader_rng = deepcopy(network_initialization_rng)
    follower_archive = Archive(feature_size, 1)
    leader_archive = Archive(feature_size)
    follower_stats, leader_stats = (initialize_stats(iterations), initialize_stats(iterations))
    diagnostics.update(mode='pairnet_dual_batch', follower_candidate_count=3, leader_candidate_count=5,
        follower=follower_stats, leader=leader_stats)
    try:
        follower_pos = latin_hypercube(follower_count, dimension, rng) * span + lower_bound
        leader_pos = rng.random((leader_count, dimension)) * span + lower_bound
        if initial_position is not None:
            follower_pos[0] = initial_position
        follower_fit, leader_fit = (evaluate_rows(follower_pos, evaluate), evaluate_rows(leader_pos,
            evaluate))
        best_fitness, best_position = update_best(np.inf, None, np.vstack((follower_pos, leader_pos)),
            np.r_[follower_fit, leader_fit])
        convergence.append(best_fitness)
        # Initialization is iteration 1, matching the original MATLAB source.
        for iteration in range(2, iterations + 1):
            coefficient_b, coefficient_a = (2 - iteration / iterations, 1 - iteration / iterations)
            progress = iteration / iterations
            bonus = 0
            follower_metric, trained = follower_network.update(follower_archive, iteration,
                follower_rng, False, enabled=True)
            follower_stats['accuracy'][iteration - 1] = follower_metric
            follower_stats['training_events'] += trained
            # Each chosen follower move is accepted unconditionally. Its position
            # can therefore guide the next follower before its score is known.
            # Only pure batch objectives with enough remaining budget use this.
            evaluation_state = getattr(evaluate, 'evaluation_state', None)
            can_batch = callable(getattr(evaluate, 'evaluate_batch', None)) and callable(evaluation_state)
            if can_batch:
                used, budget = evaluation_state()
                can_batch = budget - used >= follower_count
            if can_batch:
                old_fitnesses = follower_fit.copy()
                selections = []
                # select() reads only count from the archive. Preserve its exact
                # per-follower gate while real labels await their actual scores.
                selection_archive = copy(follower_archive)
                for i in range(follower_count):
                    leader_index = (i + 1) % leader_count
                    old_position = follower_pos[i].copy()
                    previous = follower_pos[i - 1] if i > 0 else leader_pos[leader_index]
                    candidates = make_follower_candidates(old_position, previous, leader_pos[leader_index],
                        leader_pos, coefficient_a, lower_bound, upper_bound, rng)
                    features = build_pair_features(candidates, old_position, best_position, lower_bound,
                        span, progress)
                    selected, by_network = follower_network.select(features, selection_archive,
                        follower_metric, follower_rng, False, bonus)
                    selections.append((features[selected].copy(), by_network))
                    follower_pos[i] = candidates[selected].copy()
                    selection_archive.count = min(selection_archive.count + 1, len(selection_archive.X))
                selected_fitnesses = evaluate_rows(follower_pos, evaluate)
                for i, (selected_features, by_network) in enumerate(selections):
                    selected_fitness = selected_fitnesses[i]
                    improved = selected_fitness < old_fitnesses[i]
                    count_selected(follower_stats, improved, by_network)
                    follower_archive.add(selected_features, float(improved))
                    follower_fit[i] = selected_fitness
            else:
                # Generate/select follower moves using this version's own rule.
                for i in range(follower_count):
                    leader_index = (i + 1) % leader_count
                    old_position, old_fitness = (follower_pos[i].copy(), follower_fit[i])
                    previous = follower_pos[i - 1] if i > 0 else leader_pos[leader_index]
                    by_network = None
                    candidates = make_follower_candidates(old_position, previous, leader_pos[leader_index],
                        leader_pos, coefficient_a, lower_bound, upper_bound, rng)
                    features = build_pair_features(candidates, old_position, best_position, lower_bound,
                        span, progress)
                    selected, by_network = follower_network.select(features, follower_archive,
                        follower_metric, follower_rng, False, bonus)
                    selected_fitness = evaluate(candidates[selected])
                    selected_position = candidates[selected].copy()
                    improved = selected_fitness < old_fitness
                    count_selected(follower_stats, improved, by_network)
                    follower_archive.add(features[selected], float(improved))
                    follower_pos[i], follower_fit[i] = (selected_position, selected_fitness)
            for i in range(follower_count):
                leader_index = (i + 1) % leader_count
                if follower_fit[i] < leader_fit[leader_index]:
                    old_position, old_fitness = (leader_pos[leader_index].copy(), leader_fit[leader_index])
                    leader_pos[leader_index], leader_fit[leader_index] = (follower_pos[i],
                        follower_fit[i])
                    follower_pos[i], follower_fit[i] = (old_position, old_fitness)
            best_fitness, best_position = update_best(best_fitness, best_position, follower_pos,
                follower_fit)
            best_fitness, best_position = update_best(best_fitness, best_position, leader_pos,
                leader_fit)
            # Leaders independently generate five candidates each.
            leader_metric, trained = leader_network.update(leader_archive, iteration, leader_rng,
                False, enabled=True)
            leader_stats['accuracy'][iteration - 1] = leader_metric
            leader_stats['training_events'] += trained
            for i in range(leader_count):
                candidates = np.vstack([make_leader_candidate(leader_pos[i], best_position,
                    coefficient_b, lower_bound, upper_bound, rng) for _ in range(5)])
                features = build_pair_features(candidates, leader_pos[i], best_position, lower_bound,
                    span, progress)
                by_network = None
                selected, by_network = leader_network.select(features, leader_archive, leader_metric,
                    leader_rng, False)
                candidate_fit = evaluate(candidates[selected])
                candidate = candidates[selected].copy()
                improved_global = candidate_fit < best_fitness
                label = improved_global
                count_selected(leader_stats, label, by_network)
                leader_archive.add(features[selected], float(label))
                if improved_global:
                    leader_fit[i], leader_pos[i] = (best_fitness, best_position.copy())
                    best_fitness, best_position = (candidate_fit, candidate)
            # Re-evaluate the population and quadratic interpolation candidates.
            population = np.vstack((follower_pos, leader_pos))
            population_fitness = evaluate_rows(population, evaluate)
            interpolated = quadratic_interpolation(population, population_fitness, best_position,
                best_fitness, lower_bound, upper_bound)
            interpolated_fitness = evaluate_rows(interpolated, evaluate)
            best_fitness, best_position = update_best(best_fitness, best_position, interpolated,
                interpolated_fitness)
            convergence.append(best_fitness)
    finally:
        finalize_stats(follower_stats, follower_archive)
        finalize_stats(leader_stats, leader_archive)
        for key in ('network_selection_count', 'random_selection_count', 'training_events'):
            diagnostics[key] = follower_stats[key] + leader_stats[key]
        metric_name = 'mean_validation_accuracy'
        metrics = np.array([follower_stats[metric_name], leader_stats[metric_name]])
        diagnostics[metric_name] = float(np.mean(metrics[np.isfinite(metrics)])) if np.any(np.isfinite(metrics)) else np.nan
        diagnostics['selected_improvement_rate'] = (follower_stats['selected_improvements'] + leader_stats['selected_improvements']) / max(1,
            follower_stats['selected_candidates'] + leader_stats['selected_candidates'])
        diagnostics['archive_count'] = follower_archive.count + leader_archive.count


def _random_coefficients(rng, dimension):
    if rng.random() < 0.5:
        return (-1 + 2 * rng.random(), rng.random())
    return (-1 + 2 * rng.random(dimension), rng.random(dimension))


def build_pair_features(candidates, reference, best, lower_bound, span, progress):
    candidate_norm = (candidates - lower_bound) / span
    reference_norm, best_norm = ((reference - lower_bound) / span, (best - lower_bound) / span)
    delta_reference, delta_best = (candidate_norm - reference_norm, candidate_norm - best_norm)
    guide = best_norm - reference_norm
    step_norm = np.linalg.norm(delta_reference, axis=1)
    best_distance = np.linalg.norm(delta_best, axis=1)
    alignment = np.sum(delta_reference * guide, axis=1) / np.maximum(step_norm * np.linalg.norm(guide),
        1e-12)
    scale = np.sqrt(candidates.shape[1])
    features = np.column_stack((delta_reference, delta_best, np.full(len(candidates), progress),
        step_norm / scale, best_distance / scale, alignment))
    features[~np.isfinite(features)] = 0
    return features


def make_follower_candidates(current, previous, leader, leaders, coefficient_a, lower_bound,
    upper_bound, rng):
    dimension = current.size
    random_r, random_r1 = _random_coefficients(rng, dimension)
    follow = 2 * random_r1 * np.cos(2 * np.pi * random_r) * (leader - current) + leader
    chain = 0.5 * (current + previous)
    distance = np.linalg.norm(current - leader)
    mean_distance = max(np.mean(np.linalg.norm(leaders - current, axis=1)), np.finfo(float).eps)
    if distance > 0.1 * mean_distance and rng.random() < 0.3:
        explore = current + (rng.random(dimension) - 0.5) * 0.1 * distance
    else:
        target = rng.random(dimension) * (upper_bound - lower_bound) + lower_bound
        explore = current + coefficient_a * random_r1 * (target - current)
    return bound_position(np.vstack((follow, chain, explore)), lower_bound, upper_bound)


def make_leader_candidate(leader, best, coefficient_b, lower_bound, upper_bound, rng):
    random_r, random_r3 = _random_coefficients(rng, leader.size)
    sign = 1 if rng.random() < 0.5 else -1
    candidate = coefficient_b * random_r3 * np.cos(2 * np.pi * random_r) * (best - leader) + sign * best
    return bound_position(candidate, lower_bound, upper_bound)


def initialize_stats(iterations):
    stats = {key: 0 for key in ('network_selection_count', 'random_selection_count', 'training_events',
        'selected_candidates', 'selected_improvements')}
    stats['accuracy'] = np.full(iterations, np.nan)
    return stats


def count_selected(stats, improved, by_network=None):
    stats['selected_candidates'] += 1
    stats['selected_improvements'] += int(improved)
    if by_network is not None:
        stats['network_selection_count' if by_network else 'random_selection_count'] += 1


def finalize_stats(stats, archive):
    values = stats['accuracy']
    finite = values[np.isfinite(values)]
    stats['mean_validation_accuracy'] = float(finite.mean()) if len(finite) else np.nan
    stats['selected_improvement_rate'] = stats['selected_improvements'] / max(1, stats['selected_candidates'])
    stats['archive_count'] = archive.count
