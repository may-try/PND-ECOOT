"""Task allocation with marginal-length move proposals.

Keep50% swap and50% move. Only the move branch changes: enumerate transfers
from tied-longest routes, reorder with the real deterministic task decoder and
require known-feasible edges. Prefer lower maximum length with no total-length
increase; otherwise allow equal maximum with lower total. Sample uniformly in
the selected pool, or fall back to the original move. Pools are cached by the
repaired best assignment for the fixed distance/feasibility matrices.

Proxy route ordering is extra computation, recorded separately; it never calls
the full objective. Network features, archive gates, labels and acceptance are
unchanged. This is a scene-aware proposal change, not a neural-network change.
"""
from copy import deepcopy, copy
from time import perf_counter
import numpy as np
from .common import evaluate_rows, latin_hypercube, quadratic_interpolation, update_best
from .networks import Archive, PairNetwork
from .PairNet_dual_batch import (
    make_follower_candidates, make_leader_candidate, build_pair_features,
    initialize_stats, count_selected, finalize_stats,
)


class _MarginalExplore:
    LENGTH_EPS=1e-9

    def __init__(self,context,lower,upper,rng):
        if not isinstance(context, dict):
            raise ValueError('Task discrete explore requires task_search_context')
        count = context.get('uav_count')
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError('Task discrete explore requires a positive integer uav_count')
        self.count = int(count)
        self.dimension = lower.size
        self.allow_empty = bool(context.get("allow_empty", False))
        self.dynamic = context.get("dynamic_problem")
        if self.dimension < self.count and not self.allow_empty:
            raise ValueError('Each UAV requires at least one task')
        if not (np.all(lower == 0.) and np.all(upper == self.count)):
            raise ValueError('Task discrete explore requires task gene bounds [0, uav_count]')
        distances = np.asarray(context.get('distance_matrix'))
        if (distances.dtype.kind not in 'iuf' or distances.shape != (self.dimension + 1,) * 2
                or not np.isfinite(distances).all() or np.any(distances < 0.)):
            raise ValueError('Task distance_matrix must be finite nonnegative (task_count+1, task_count+1)')
        self.distances = distances.astype(float, copy=True)
        source = deepcopy(rng)
        entropy = source.integers(0, 2**32, size=4, dtype=np.uint32)
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(8641,)))
        self.route_cache = {}
        self.stats = dict(discrete_candidates_generated=0, discrete_swaps_generated=0,
            discrete_moves_generated=0, discrete_move_fallbacks=0, discrete_single_uav_fallbacks=0,
            discrete_route_cache_hits=0, discrete_route_cache_misses=0,
            discrete_extra_objective_evaluations=0)
        feasible=np.asarray(context.get('feasible_matrix'))
        if feasible.dtype.kind!='b' or feasible.shape!=self.distances.shape:
            raise ValueError('Marginal task move requires a boolean feasible_matrix matching distance_matrix')
        self.feasible=feasible.copy()
        self.pool_cache={}
        self.stats.update(marginal_move_requests=0,marginal_pool_builds=0,marginal_pool_cache_hits=0,
            marginal_transfers_examined=0,marginal_route_orderings=0,marginal_infeasible_transfers=0,
            marginal_primary_pool_entries=0,marginal_transition_pool_entries=0,
            marginal_primary_proposals=0,marginal_transition_proposals=0,
            marginal_original_move_fallbacks=0,marginal_singleton_sources_skipped=0,
            marginal_pool_seconds=0.,marginal_proposed_delta_max_sum=0.,marginal_proposed_delta_total_sum=0.)

    def _route_lengths(self, owners):
        key = tuple(owners)
        if key in self.route_cache:
            self.stats['discrete_route_cache_hits'] += 1
            return self.route_cache[key]
        from task_allocation.allocation import order_assignment
        if self.dynamic is not None:
            lengths = self.dynamic.lengths(owners)
            self.route_cache[key] = lengths
            self.stats["discrete_route_cache_misses"] += 1
            return lengths
        sequences = order_assignment(owners, self.distances, self.count)
        lengths = np.array([
            sum(self.distances[a, b] for a, b in zip([0, *route], [*route, 0]))
            for route in sequences
        ])
        self.route_cache[key] = lengths
        self.stats['discrete_route_cache_misses'] += 1
        return lengths

    def _swap(self, owners):
        available = np.unique(owners) if self.allow_empty else np.arange(1, self.count+1)
        if len(available) < 2:
            if self.allow_empty and len(owners):
                task = int(self.rng.integers(len(owners)))
                choices = np.setdiff1d(np.arange(1,self.count+1), owners[task])
                owners[task] = self.rng.choice(choices)
            return
        left, right = self.rng.choice(available, size=2, replace=False)
        a = self.rng.choice(np.flatnonzero(owners == left))
        b = self.rng.choice(np.flatnonzero(owners == right))
        owners[a], owners[b] = owners[b], owners[a]
        self.stats['discrete_swaps_generated'] += 1

    def _candidate_pool(self,owners):
        key=tuple(owners)
        if key in self.pool_cache:
            self.stats['marginal_pool_cache_hits']+=1
            return self.pool_cache[key]
        from task_allocation.allocation import order_assignment
        started=perf_counter();primary=[];transition=[]
        self.stats['marginal_pool_builds']+=1
        try:
            lengths=self._route_lengths(owners);maximum=float(lengths.max());total=float(lengths.sum())
            sources=np.flatnonzero(np.abs(lengths-maximum)<=self.LENGTH_EPS)+1
            for source in sources:
                tasks=np.flatnonzero(owners==source)
                if len(tasks)<(1 if self.allow_empty else 2):
                    self.stats['marginal_singleton_sources_skipped']+=1
                    continue
                for task in tasks:
                    for target in range(1,self.count+1):
                        if target==source:continue
                        candidate=owners.copy();candidate[task]=target
                        self.stats['marginal_transfers_examined']+=1
                        routes=(self.dynamic.order(candidate) if self.dynamic is not None else
                                order_assignment(candidate,self.distances,self.count))
                        self.stats['marginal_route_orderings']+=1
                        feasible=(self.dynamic.feasible(candidate) if self.dynamic is not None else
                                  all(self.feasible[a,b] for route in routes for a,b in zip([0,*route],[*route,0])))
                        if not feasible:
                            self.stats['marginal_infeasible_transfers']+=1
                            continue
                        new_lengths=(self.dynamic.lengths(candidate) if self.dynamic is not None else
                                    np.array([sum(self.distances[a,b] for a,b in zip([0,*route],[*route,0])) for route in routes]))
                        dm=float(new_lengths.max()-maximum);dt=float(new_lengths.sum()-total)
                        entry=(candidate.astype(float)-.5,dm,dt)
                        if dm < -self.LENGTH_EPS and dt <= self.LENGTH_EPS:primary.append(entry)
                        elif dm <= self.LENGTH_EPS and dt < -self.LENGTH_EPS:transition.append(entry)
            self.stats['marginal_primary_pool_entries']+=len(primary)
            self.stats['marginal_transition_pool_entries']+=len(transition)
            result=(tuple(primary),'primary') if primary else ((tuple(transition),'transition') if transition else ((),'fallback'))
            self.pool_cache[key]=result
            return result
        finally:self.stats['marginal_pool_seconds']+=perf_counter()-started

    def __call__(self,best,original_explore):
        if self.count==1:
            self.stats['discrete_single_uav_fallbacks']+=1
            return original_explore.copy()
        from task_allocation.allocation import repair_assignment
        owners=repair_assignment(np.minimum(self.count,np.floor(best).astype(int)+1),self.count, allow_empty=self.allow_empty)
        self.stats['discrete_candidates_generated']+=1
        if self.rng.random()<.5:
            self._swap(owners)
        else:
            self.stats['marginal_move_requests']+=1
            pool,kind=self._candidate_pool(owners)
            if pool:
                candidate,dm,dt=pool[int(self.rng.integers(len(pool)))]
                self.stats['marginal_'+kind+'_proposals']+=1
                self.stats['discrete_moves_generated']+=1
                self.stats['marginal_proposed_delta_max_sum']+=dm
                self.stats['marginal_proposed_delta_total_sum']+=dt
                return candidate.copy()
            # Identical original move and draw order when no qualified transfer.
            self.stats['marginal_original_move_fallbacks']+=1
            lengths=self._route_lengths(owners)
            source=int(np.argmax(lengths))+1;target=int(np.argmin(lengths))+1
            tasks=np.flatnonzero(owners==source)
            if source==target or len(tasks)<(1 if self.allow_empty else 2):
                self.stats['discrete_move_fallbacks']+=1
                self._swap(owners)
            else:
                owners[self.rng.choice(tasks)]=target
                self.stats['discrete_moves_generated']+=1
        return owners.astype(float)-.5


def PairNet_dual_batch_task_marginal(population_size, iterations, lower_bound, upper_bound, evaluate, initial_position,
    rng, convergence, diagnostics):
    """Run this version directly; evaluate(position) returns a scalar.
    Update the supplied convergence list and diagnostics dictionary.
    Validation, evaluation budget and returned best are handled by optimize."""
    explore = _MarginalExplore(getattr(evaluate, 'task_search_context', None),
        lower_bound, upper_bound, rng)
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
    diagnostics.update(mode='pairnet_dual_batch_task_marginal',
        feature_size=feature_size, hidden_size=hidden_size,
        move_policy='marginal_length_pools_with_original_fallback',
        proposal_feasibility='stored_edge_flags', length_epsilon_m=_MarginalExplore.LENGTH_EPS,
        leader_acceptance='original_global_record_exchange',
        discrete_explore_enabled=True, gate_metric='archive_accuracy',
        follower_label='improve_self', leader_label='improve_global',
        discrete_reference='generation_time_best_assignment',
        discrete_selection_stream='private_clone_v1', follower_candidate_count=3, leader_candidate_count=5,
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
                    candidates[2] = explore(best_position, candidates[2])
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
                    candidates[2] = explore(best_position, candidates[2])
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
        diagnostics.update(explore.stats)

