"""ESC: complete algorithm from +algorithm/private/ESC.m."""
from math import gamma
import numpy as np
from .common import (evaluate_rows)


def ESC(population_size, iterations, lower_bound, upper_bound, evaluate,
        initial_position, rng, convergence, diagnostics):
    dimension = lower_bound.size
    population = lower_bound + rng.random((population_size, dimension)) * (upper_bound - lower_bound)
    if initial_position is not None:
        population[0] = initial_position
    fitness = evaluate_rows(population, evaluate)
    indices = np.argsort(fitness, kind="stable")
    population, fitness = population[indices], fitness[indices]
    elite_size = 5
    best_solutions = population[:elite_size].copy()
    convergence.append(float(fitness[0]))
    calm_count = int(np.floor(.15 * population_size + .5))  # MATLAB round
    conform_count = int(np.floor(.35 * population_size + .5))
    for iteration in range(iterations):
        panic_index = np.cos(np.pi / 2 * iteration / (3 * iterations))
        indices = np.argsort(fitness, kind="stable")
        population, fitness = population[indices], fitness[indices]
        population_new = population.copy()
        weight = lambda: adaptive_levy_weight(dimension, iteration, iterations, rng)
        for i in range(population_size):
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
                    population_new[i] = population[i] + mask1 * (
                        weight1 * (calm_center - population[i]) + random_position
                        - population[i] + rng.normal(size=dimension) / 50) * panic_index
                elif i < calm_count + conform_count:
                    random_position = conform.min(axis=0) + rng.random(dimension) * np.ptp(conform, axis=0)
                    weight1, weight2 = weight(), weight()
                    mask2 = rng.random(dimension) > .5
                    population_new[i] = population[i] + mask1 * (
                        weight1 * (calm_center - population[i])
                        + mask2 * weight2 * (panic_individual - population[i])
                        + (random_position - population[i] + rng.normal(size=dimension) / 50) * panic_index)
                else:
                    elite = best_solutions[rng.integers(elite_size)]
                    random_individual = population[rng.integers(population_size)]
                    weight1, weight2 = weight(), weight()
                    mask2 = rng.random(dimension) > .5
                    random_position = elite + weight1 * (random_individual - elite)
                    population_new[i] = population[i] + mask1 * (
                        weight1 * (elite - population[i])
                        + mask2 * weight2 * (random_individual - population[i])
                        + (random_position - population[i] + rng.normal(size=dimension) / 50) * panic_index)
            else:
                elite = best_solutions[rng.integers(elite_size)]
                random_individual = population[rng.integers(population_size)]
                weight1, weight2 = weight(), weight()
                mask1, mask2 = rng.random(dimension) > .5, rng.random(dimension) > .5
                population_new[i] = population[i] + mask1 * (
                    weight1 * (elite - population[i]) + mask2 * weight2 * (random_individual - population[i]))
        population_new = np.clip(population_new, lower_bound, upper_bound)
        fitness_new = evaluate_rows(population_new, evaluate)
        improved = fitness_new < fitness
        population[improved], fitness[improved] = population_new[improved], fitness_new[improved]
        indices = np.argsort(fitness, kind="stable")
        population, fitness = population[indices], fitness[indices]
        best_solutions = population[:elite_size].copy()
        convergence.append(float(fitness[0]))


def adaptive_levy_weight(dimension, iteration, iterations, rng):
    beta = np.clip(1.5 + .5 * np.sin(np.pi / 2 * iteration / iterations), .1, 2)
    sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    # Source explicitly calls Normal(0, sigma^2); its third argument is SD.
    numerator = rng.normal(0, sigma ** 2, dimension)
    denominator = rng.normal(0, 1, dimension)
    weight = np.abs(numerator / np.abs(denominator) ** (1 / beta))
    return weight / (np.max(weight) + np.finfo(float).eps)
