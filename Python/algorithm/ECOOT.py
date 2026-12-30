"""ECOOT: complete algorithm from +algorithm/private/ECOOT.m."""
import numpy as np
from .common import (evaluate_rows, latin_hypercube, quadratic_interpolation, update_best)


def ECOOT(population_size, iterations, lower_bound, upper_bound, evaluate,
          initial_position, rng, convergence, diagnostics):
    dimension = lower_bound.size
    leader_count = int(np.ceil(.1 * population_size))
    follower_count = population_size - leader_count
    follower_pos = latin_hypercube(follower_count, dimension, rng) * (upper_bound - lower_bound) + lower_bound
    leader_pos = rng.random((leader_count, dimension)) * (upper_bound - lower_bound) + lower_bound
    if initial_position is not None:
        follower_pos[0] = initial_position
    follower_fit = evaluate_rows(follower_pos, evaluate)
    leader_fit = evaluate_rows(leader_pos, evaluate)
    best_fitness, best_position = update_best(np.inf, None,
        np.vstack((follower_pos, leader_pos)), np.r_[follower_fit, leader_fit])
    convergence.append(float(best_fitness))
    for iteration in range(2, iterations + 1):
        coefficient_b, coefficient_a = 2 - iteration / iterations, 1 - iteration / iterations
        for i in range(follower_count):
            random_r, random_r1 = _random_coefficients(rng, dimension)
            leader_index = (i + 1) % leader_count  # MATLAB 1 + mod(i, NLeader)
            if rng.random() < .7:
                # MATLAB norm(matrix) is spectral norm, not Frobenius norm.
                distance = np.linalg.norm(follower_pos[i] - leader_pos, ord=2)
                associated_distance = np.linalg.norm(follower_pos[i] - leader_pos[leader_index])
                if distance > .1 * associated_distance and rng.random() < .3:
                    follower_pos[i] += (rng.random(dimension) - .5) * .1 * distance
                else:
                    follower_pos[i] = (2 * random_r1 * np.cos(2 * np.pi * random_r)
                                       * (leader_pos[leader_index] - follower_pos[i]) + leader_pos[leader_index])
            elif rng.random() < .5 and i != 0:
                follower_pos[i] = .5 * (follower_pos[i] + follower_pos[i - 1])
            else:
                target = rng.random(dimension) * (upper_bound - lower_bound) + lower_bound
                follower_pos[i] += coefficient_a * random_r1 * (target - follower_pos[i])
            follower_pos[i] = np.clip(follower_pos[i], lower_bound, upper_bound)
        # All moved followers are fixed here; evaluate together, then swap in
        # the original order. Pure batch support never changes RNG or updates.
        follower_fit = evaluate_rows(follower_pos, evaluate)
        for i in range(follower_count):
            leader_index = (i + 1) % leader_count
            if follower_fit[i] < leader_fit[leader_index]:
                old_position, old_fitness = leader_pos[leader_index].copy(), leader_fit[leader_index]
                leader_pos[leader_index], leader_fit[leader_index] = follower_pos[i], follower_fit[i]
                follower_pos[i], follower_fit[i] = old_position, old_fitness
        best_fitness, best_position = update_best(best_fitness, best_position,
            np.vstack((follower_pos, leader_pos)), np.r_[follower_fit, leader_fit])
        for i in range(leader_count):
            random_r, random_r3 = _random_coefficients(rng, dimension)
            sign = 1 if rng.random() < .5 else -1
            candidate = np.clip(coefficient_b * random_r3 * np.cos(2 * np.pi * random_r)
                                * (best_position - leader_pos[i]) + sign * best_position,
                                lower_bound, upper_bound)
            candidate_fitness = evaluate(candidate)
            if candidate_fitness < best_fitness:
                leader_fit[i], leader_pos[i] = best_fitness, best_position.copy()
                best_fitness, best_position = candidate_fitness, candidate.copy()
        population = np.vstack((follower_pos, leader_pos))
        population_fitness = evaluate_rows(population, evaluate)
        interpolated = quadratic_interpolation(population, population_fitness,
            best_position, best_fitness, lower_bound, upper_bound, member_mean=True)
        interpolated_fitness = evaluate_rows(interpolated, evaluate)
        # Preserve the source: interpolation replaces follower fitness only.
        for i in range(follower_count):
            follower_fit[i] = interpolated_fitness[i]
            if follower_fit[i] < best_fitness:
                best_fitness, best_position = follower_fit[i], interpolated[i].copy()
        for i in range(follower_count, population_size):
            candidate_fitness = interpolated_fitness[i]
            if candidate_fitness < best_fitness:
                leader_fit[i - follower_count] = best_fitness
                leader_pos[i - follower_count] = best_position.copy()
                best_fitness, best_position = candidate_fitness, interpolated[i].copy()
        convergence.append(float(best_fitness))


def _random_coefficients(rng, dimension):
    if rng.random() < .5:
        return -1 + 2 * rng.random(), rng.random()
    return -1 + 2 * rng.random(dimension), rng.random(dimension)
