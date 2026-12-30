"""Numerical primitives shared where the MATLAB formulas coincide."""
import numpy as np


def bound_position(position, lower_bound, upper_bound):
    bounded = np.clip(position, lower_bound, upper_bound)
    return np.where(np.isfinite(bounded), bounded, (lower_bound + upper_bound) / 2)


def evaluate_rows(positions, evaluate):
    batch = getattr(evaluate, 'evaluate_batch', None)
    if batch is not None:
        return batch(positions)
    return np.asarray([evaluate(row) for row in positions], dtype=float)


def update_best(best_fitness, best_position, positions, fitness):
    index = int(np.argmin(fitness))
    if fitness[index] < best_fitness:
        return float(fitness[index]), positions[index].copy()
    return best_fitness, best_position


def latin_hypercube(population_size, dimension, rng):
    """Five randomized smooth Latin designs with maximin selection.

    MATLAB lhsdesign defaults to five maximin refinement iterations. This
    implementation retains stratification and maximin intention, rather than
    claiming identical design generation or random sequences.
    """
    best_design, best_distance = None, -np.inf
    for _ in range(5):
        design = np.column_stack([
            (rng.permutation(population_size) + rng.random(population_size)) / population_size
            for _ in range(dimension)
        ])
        if population_size == 1:
            return design
        squared = np.sum((design[:, None, :] - design[None, :, :]) ** 2, axis=2)
        np.fill_diagonal(squared, np.inf)
        distance = np.min(squared)
        if distance > best_distance:
            best_design, best_distance = design, distance
    return best_design


def quadratic_interpolation(population, population_fitness, best_position,
                            best_fitness, lower_bound, upper_bound,
                            *, member_mean=False):
    """Componentwise heuristic, preserving ECOOT's per-member scalar mean."""
    if member_mean:
        position_mean = population.mean(axis=1, keepdims=True)
        fitness_mean = population_fitness[:, None]
    else:
        position_mean = population.mean(axis=0)
        fitness_mean = population_fitness.mean()
    f1 = population_fitness[:, None]
    numerator = ((population ** 2 - position_mean ** 2) * best_fitness
                 + (position_mean ** 2 - best_position ** 2) * f1
                 + (best_position ** 2 - population ** 2) * fitness_mean)
    denominator = 2 * ((population - position_mean) * best_fitness
                       + (position_mean - best_position) * f1
                       + (best_position - population) * fitness_mean)
    small = np.abs(denominator) < 1e-12
    denominator[small] = np.sign(denominator[small] + np.finfo(float).eps) * 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        candidate = numerator / denominator
    if member_mean:
        candidate = np.where(np.isfinite(candidate), candidate, population)
    return bound_position(candidate, lower_bound, upper_bound)
