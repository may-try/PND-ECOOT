"""Optimization loop used by PairNet_dual_value_gate_explore."""

from collections import deque
from copy import copy, deepcopy
from typing import NamedTuple

import numpy as np

from ..common import evaluate_rows, latin_hypercube, quadratic_interpolation, update_best
from ..networks import Archive, balanced_indices, sigmoid
from .path_support import (
    _ReliableNetwork,
    _validate_initial,
    build_pair_features,
    count_selected,
    finalize_stats as _legacy_finalize_stats,
    initialize_stats,
    make_follower_candidates,
    make_leader_candidate,
    record_gate_stats as _legacy_record_gate_stats,
    scene_feature_width,
)


def _positive_scale(values):
    """Positive median without overflow when two large middle values are equal."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('Gains must be finite nonnegative vectors')
    values=values[values>0]
    if not len(values):return None
    k=len(values)//2;part=np.partition(values,[k-1,k] if len(values)%2==0 else k)
    return float(.5*part[k-1]+.5*part[k]) if len(values)%2==0 else float(part[k])


def _training_weights(labels,gains,scale=None):
    labels=np.asarray(labels,dtype=float).ravel();gains=np.asarray(gains,dtype=float)
    if gains.shape!=labels.shape or not np.isfinite(labels).all() or not np.isin(labels,[0.,1.]).all():
        raise ValueError('Binary labels and aligned gains are required')
    measured=_positive_scale(gains)
    if np.any((labels==0)&(gains>0)):
        raise ValueError('A negative label cannot have positive global gain')
    if scale is None:scale=measured
    if scale is not None and (not np.isscalar(scale) or not np.isfinite(scale) or scale<=0):
        raise ValueError('Gain scale must be positive and finite')
    weights=np.ones(len(labels))
    if scale is not None:
        with np.errstate(over='ignore',invalid='raise'):
            weights[labels==1]+=np.minimum(gains[labels==1]/scale,2.)
    for label in (0.,1.):
        mask=labels==label
        if mask.any():weights[mask]/=weights[mask].mean()
    return weights


class _ValueArchive(Archive):
    """Original ring order, plus raw global gain; no objective values are cached."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.gains=np.zeros(len(self.X))
    def add(self,features,target,gain=0.):
        features=np.asarray(features);label=np.asarray(target)
        if features.shape!=(self.X.shape[1],) or features.dtype.kind not in 'iuf' or not np.isfinite(features).all():
            raise ValueError('Invalid archive features')
        if label.ndim!=0 or label.dtype.kind not in 'biuf' or not np.isfinite(label) or label.item() not in (0,1):
            raise ValueError('Archive label must be binary')
        if not np.isscalar(gain) or not np.isfinite(gain) or gain<0 or (gain>0 and not label.item()):
            raise ValueError('Invalid global gain or inconsistent label')
        index=self.next;super().add(features,float(label));self.gains[index]=gain


class _Choice(NamedTuple):
    selected: int
    network_pick: int
    probability: float
    gate_probability: float
    count: int
    scale: float
    global_fitness: float
    global_feasible: bool
    valid_prediction: bool


def _ips_advantage(reward,probability,count,selected_is_best):
    """Selected-action estimate of NN policy value minus uniform policy value."""
    if not np.isfinite(reward) or not 0<=reward<=1 or not np.isfinite(probability) or not 0<probability<=1 or isinstance(count,bool) or not isinstance(count,(int,np.integer)) or count<1:
        raise ValueError('Invalid reward/propensity/candidate count')
    return float(reward*((1. if selected_is_best else 0.)-1./count)/probability)


class _ValueNetwork(_ReliableNetwork):
    """Same tanh/sigmoid network; weighted BCE and optional prequential utility."""
    MIN_UTILITY_FEEDBACK=60
    UTILITY_PENALTY=2.  # Rolling heuristic, deliberately not a claimed95% CI.
    P_MAX=.9
    def __init__(self,*args,weighted_training=True,utility_gate=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.weighted_training=weighted_training;self.utility_gate=utility_gate
        self.last_choice=None;self.last_classification_metric=np.nan
        self.positive_gains=deque(maxlen=self.WINDOW_CAPACITY);self.cached_scale=None
        keys=('advantage','reward','propensity','global_before','selected_fitness','raw_gain','scale','gate_probability','count','chosen_is_nn_best')
        self.utility={k:np.zeros(self.WINDOW_CAPACITY) for k in keys}
        self.utility_count=0;self.utility_next=0;self.utility_total=0
        self.max_class_weight_error=0.;self.min_training_weight=1.;self.max_training_weight=1.

    def utility_summary(self):
        n=self.utility_count
        if not n:return dict(count=0,mean=np.nan,lower=0.,positive_rewards=0)
        z=self.utility['advantage'][:n];positive=int(np.count_nonzero(self.utility['reward'][:n]>0))
        average=float(np.mean(z));lower=0.
        if n>=self.MIN_UTILITY_FEEDBACK and positive:
            lower=float(average-self.UTILITY_PENALTY*np.std(z,ddof=1)/np.sqrt(n))
        return dict(count=n,mean=average,lower=lower,positive_rewards=positive)

    def update(self,archive,iteration,rng):
        metric,trained=super().update(archive,iteration,rng)
        self.last_classification_metric=metric
        return (self.utility_summary()['lower'] if self.utility_gate else metric),trained

    def gate_probability(self,metric):
        if not self.utility_gate:return super().gate_probability(metric)
        if not self.trained or not np.isfinite(metric):return 0.
        return float(np.clip(metric,0.,self.P_MAX))

    def train(self,archive,rng):
        if not self.weighted_training:return super().train(archive,rng)
        features,targets=archive.values()
        if not isinstance(archive,_ValueArchive):raise ValueError('Weighted training requires gain metadata')
        # Scale uses only the archive available BEFORE this training update.
        scale=_positive_scale(archive.gains[:archive.count])
        # Same balanced draws, minibatch size,10 SGD steps, gradient clipping/L2.
        for _ in range(10):
            indices=balanced_indices(targets,128,rng);batch,target=features[indices],targets[indices]
            weights=_training_weights(target,archive.gains[indices],scale)
            for label in (0.,1.):
                mask=target.ravel()==label
                if mask.any():self.max_class_weight_error=max(self.max_class_weight_error,abs(float(weights[mask].mean())-1.))
            self.min_training_weight=min(self.min_training_weight,float(weights.min()))
            self.max_training_weight=max(self.max_training_weight,float(weights.max()))
            hidden=np.tanh(batch@self.W1+self.b1);prediction=sigmoid(hidden@self.W2+self.b2)
            self._apply_gradient(batch,hidden,(prediction-target)*weights[:,None]/weights.sum())
        self.trained=True

    def _choice(self,features,selected,p,global_fitness,global_feasible,network_pick,valid):
        if not np.isfinite(global_fitness) or not isinstance(global_feasible,(bool,np.bool_)):
            raise ValueError('A known finite global reference and feasibility flag are required')
        if self.cached_scale is None and self.positive_gains:self.cached_scale=_positive_scale(list(self.positive_gains))
        scale=self.cached_scale if self.cached_scale is not None else max(abs(float(global_fitness)),1e-12)
        k=len(features);q=p*int(valid and selected==network_pick)+(1.-p)/k
        token=_Choice(int(selected),int(network_pick),float(q),float(p),k,float(scale),float(global_fitness),bool(global_feasible),bool(valid))
        self.last_choice=token;return token

    def _network_pick(self,features):
        if not self.trained:return -1,False
        logits=self.forward(features).ravel()
        if not np.isfinite(logits).all():return -1,False
        return int(np.argmax(sigmoid(logits))),True

    def select(self,features,archive,metric,rng,*,global_fitness,global_feasible):
        if np.asarray(features).ndim!=2 or not len(features):raise ValueError('Nonempty candidate features required')
        network_pick,valid=self._network_pick(features)
        p=self.gate_probability(metric) if archive.count>=60 and valid else 0.
        by_network=bool(rng.random()<p)
        selected=network_pick if by_network else int(rng.integers(len(features)))
        self._choice(features,selected,p,global_fitness,global_feasible,network_pick,valid)
        return selected,by_network

    def remember_random(self,features,selected,*,global_fitness,global_feasible):
        pick,valid=self._network_pick(features)
        self._choice(features,selected,0.,global_fitness,global_feasible,pick,valid)

    def feedback(self,predicted_score,label,token,selected_fitness,selected_feasible):
        if not isinstance(token,_Choice) or not np.isscalar(selected_fitness) or not np.isfinite(selected_fitness) or not isinstance(selected_feasible,(bool,np.bool_)) or not isinstance(label,(bool,np.bool_)):
            raise ValueError('Invalid completed objective feedback')
        p,q,k=token.gate_probability,token.probability,token.count
        if isinstance(k,bool) or not isinstance(k,int) or k<1 or isinstance(token.selected,bool) or not isinstance(token.selected,int) or not 0<=token.selected<k or not np.isfinite(p) or not 0<=p<=self.P_MAX or not np.isfinite(q) or not 0<q<=1 or not np.isfinite(token.scale) or token.scale<=0 or not np.isfinite(token.global_fitness) or not isinstance(token.global_feasible,bool) or not isinstance(token.valid_prediction,bool):
            raise ValueError('Invalid saved selection metadata')
        if token.valid_prediction and (isinstance(token.network_pick,bool) or not isinstance(token.network_pick,int) or not 0<=token.network_pick<k):
            raise ValueError('Invalid saved network argmax')
        if not token.valid_prediction and (token.network_pick!=-1 or p!=0.):
            raise ValueError('An invalid prediction cannot participate')
        chosen=token.valid_prediction and token.selected==token.network_pick
        expected=p*int(chosen)+(1.-p)/k
        if not np.isclose(q,expected,rtol=1e-13,atol=0):raise ValueError('Saved propensity does not match actual mixture')
        gain=0.
        if token.global_feasible and selected_feasible and selected_fitness<token.global_fitness:
            with np.errstate(over='ignore'):gain=float(np.minimum(np.float64(token.global_fitness)-np.float64(selected_fitness),np.finfo(float).max))
        if gain>0 and not label:raise ValueError('Global improvement must have a positive role label')
        with np.errstate(over='ignore'):reward=float(np.clip(np.float64(gain)/token.scale,0.,1.))
        # Observe the exact prediction saved BEFORE the true evaluation.
        super().observe(predicted_score,label)
        if token.valid_prediction and np.isfinite(predicted_score):
            z=_ips_advantage(reward,q,k,chosen);i=self.utility_next
            record=dict(advantage=z,reward=reward,propensity=q,global_before=token.global_fitness,
                selected_fitness=selected_fitness,raw_gain=gain,scale=token.scale,
                gate_probability=p,count=k,chosen_is_nn_best=float(chosen))
            for key,value in record.items():self.utility[key][i]=value
            self.utility_next=(i+1)%self.WINDOW_CAPACITY;self.utility_count=min(self.utility_count+1,self.WINDOW_CAPACITY);self.utility_total+=1
        if gain>0:self.positive_gains.append(gain);self.cached_scale=None
        return gain


def record_gate_stats(stats,network,metric,iteration):
    _legacy_record_gate_stats(stats,network,network.last_classification_metric,iteration)
    index=iteration-1;u=network.utility_summary()
    stats['gate_probability'][index]=network.gate_probability(metric)
    for key,value in (('utility_advantage',u['mean']),('utility_conservative_score',u['lower']),
                      ('utility_feedback_count',u['count']),('utility_positive_reward_count',u['positive_rewards'])):
        if key not in stats:stats[key]=np.full(len(stats['gate_probability']),np.nan)
        stats[key][index]=value


def finalize_stats(stats,archive,network):
    _legacy_finalize_stats(stats,archive,network)
    stats['utility_final']=network.utility_summary();stats['utility_total_feedback']=network.utility_total
    stats['utility_window_next']=network.utility_next
    stats['utility_window']={k:v[:network.utility_count].copy() for k,v in network.utility.items()}
    stats['training_weight_min']=network.min_training_weight;stats['training_weight_max']=network.max_training_weight
    stats['training_class_weight_mean_max_error']=network.max_class_weight_error



def optimize_path(population_size, iterations, lower_bound, upper_bound, evaluate, initial_position,
    rng, convergence, diagnostics, *, network_enabled=True, initializer=None,
    reuse_fitness=False, greedy_follower=False, audit=None, feasible_labels=True, evaluated_feasibility=None, protect_feasible=False, local_explore=None, follower_enabled=True, leader_enabled=True, weighted_training=True, utility_gate=True):
    """Run this version directly; evaluate(position) returns a scalar.
    Update the supplied convergence list and diagnostics dictionary.
    Validation, evaluation budget and returned best are handled by optimize."""
    if evaluated_feasibility is None:
        evaluated_feasibility = getattr(evaluate, 'evaluated_feasibility', None)
    if not callable(evaluated_feasibility):
        raise ValueError('Previously evaluated feasibility callback is required')
    if local_explore is not None and not callable(local_explore):
        raise ValueError('local_explore must be callable or None')
    for flag in (network_enabled,follower_enabled,leader_enabled,weighted_training,utility_gate):
        if not isinstance(flag,(bool,np.bool_)):raise ValueError('Network role switches must be boolean')
    follower_active=bool(network_enabled and follower_enabled)
    leader_active=bool(network_enabled and leader_enabled)
    controls=getattr(evaluate,'path_search_context',{}).get('experiment_controls',{})
    early_stop=bool(controls.get('early_stop',False))
    stalled_rounds=0
    if early_stop:diagnostics.update(stopped_early=False,early_stop_minimum=20,early_stop_window=10,early_stop_tolerance=1e-4)
    dimension = lower_bound.size
    span = upper_bound - lower_bound
    leader_count = min(population_size - 1, max(1, int(np.ceil(0.1 * population_size))))
    follower_count = population_size - leader_count
    # Clone auxiliary RNG streams; never advance the search RNG for training.
    network_initialization_rng = deepcopy(rng)
    hidden_size = min(32, max(12, dimension))
    scene_features = getattr(evaluate, 'scene_features', None)
    scene_width = scene_feature_width(scene_features)
    complete = bool(getattr(scene_features, 'complete_pair_features', False))
    feature_size = scene_width if complete else 2 * dimension + 4 + scene_width
    extra_width = feature_size - (2 * dimension + 4)
    follower_network = _ValueNetwork(feature_size, hidden_size, network_initialization_rng, weighted_training=weighted_training, utility_gate=utility_gate)
    leader_network = _ValueNetwork(feature_size, hidden_size, network_initialization_rng, weighted_training=weighted_training, utility_gate=utility_gate)
    # Derive role streams from a private snapshot, never advancing search RNG.
    stream_source = deepcopy(rng)
    entropy = stream_source.integers(0, 2**32, size=4, dtype=np.uint32)
    follower_seed, leader_seed, follower_train_seed, leader_train_seed, explore_seed = np.random.SeedSequence(entropy).spawn(5)
    follower_rng = np.random.default_rng(follower_seed)
    leader_rng = np.random.default_rng(leader_seed)
    follower_train_rng = np.random.default_rng(follower_train_seed)
    leader_train_rng = np.random.default_rng(leader_train_seed)
    explore_rng = np.random.default_rng(explore_seed)
    scene_statistics = dict(scene_feature_computations=0, scene_candidates_processed=0,
                            scene_feature_seconds=0.)
    initial_scene_counters = dict(getattr(scene_features, 'stats', {}))
    follower_archive = _ValueArchive(feature_size, 1)
    leader_archive = _ValueArchive(feature_size)
    follower_stats, leader_stats = (initialize_stats(iterations), initialize_stats(iterations))
    diagnostics.update(mode='pairnet_dual_value_gate', weighted_training=bool(weighted_training), utility_gate=bool(utility_gate),
        utility_min_feedback=60, utility_penalty=2., utility_bound_kind='heuristic_not_95CI', follower_enabled=follower_active, leader_enabled=leader_active, shadow_training=True, protect_feasible=bool(protect_feasible),
        local_explore=local_explore is not None, feasibility_rejections=0, leader_feasibility_rejections=0,
        population_feasible_counts=[], proposal_chain='provisional_batch_then_commit', reuse_fitness=bool(reuse_fitness),
        greedy_follower=bool(greedy_follower), follower_rejections=0, population_rechecks=0, feature_size=feature_size, hidden_size=hidden_size,
        scene_feature_width=extra_width, gate_metric='prequential_ips_global_gain' if utility_gate else 'prequential_balanced_accuracy',
        follower_label='feasible_improve_self' if feasible_labels else 'improve_self',
        leader_label='feasible_improve_global' if feasible_labels else 'improve_global',
        feasible_labels=bool(feasible_labels),
        reliability_min_class_count=_ReliableNetwork.MIN_CLASS_COUNT,
        reliability_window_capacity=_ReliableNetwork.WINDOW_CAPACITY,
        legacy_accuracy_rng_draws_replayed=True,
        scene_features_zero=bool(getattr(scene_features, 'is_zero', False)) and not complete,
        node_features_enabled=complete,
        node_features_zero=bool(getattr(scene_features, 'is_zero', False)) and complete,
        network_enabled=bool(network_enabled), selection_streams='selection_training_separate_v1', follower_candidate_count=3, leader_candidate_count=5,
        follower=follower_stats, leader=leader_stats)
    for stats in (follower_stats,leader_stats):
        for key in ('fitness_improvements','feasible_fitness_improvements','infeasible_fitness_improvements','positive_labels','infeasible_positive_labels'):
            stats[key]=0
    try:
        follower_pos = latin_hypercube(follower_count, dimension, rng) * span + lower_bound
        leader_pos = rng.random((leader_count, dimension)) * span + lower_bound
        if initial_position is not None:
            follower_pos[0] = initial_position
        if initializer is None:
            follower_fit = evaluate_rows(follower_pos, evaluate)
            follower_feasible = _evaluated_flags(evaluated_feasibility, follower_pos)
            leader_fit = evaluate_rows(leader_pos, evaluate)
            leader_feasible = _evaluated_flags(evaluated_feasibility, leader_pos)
        else:
            initial, values, info = initializer(np.vstack((follower_pos, leader_pos)), evaluate)
            _validate_initial(initial, values, population_size, lower_bound, upper_bound)
            follower_pos, leader_pos = initial[:follower_count].copy(), initial[follower_count:].copy()
            follower_fit, leader_fit = values[:follower_count].copy(), values[follower_count:].copy()
            diagnostics['initialization'] = info
            cv=np.asarray(info['constraint_violation'])
            if cv.shape!=(population_size,) or not np.isfinite(cv).all() or np.any(cv<0):
                raise ValueError('Initializer must supply evaluated constraint violation per row')
            follower_feasible=(cv[:follower_count]<=1e-12).copy()
            leader_feasible=(cv[follower_count:]<=1e-12).copy()
        diagnostics['initial_positions'] = np.vstack((follower_pos, leader_pos)).copy()
        diagnostics['initial_fitness'] = np.r_[follower_fit, leader_fit].copy()
        best_fitness, best_position = update_best(np.inf, None, np.vstack((follower_pos, leader_pos)),
            np.r_[follower_fit, leader_fit])
        elite_fit, elite_pos = _update_feasible_elite(np.inf, None, np.vstack((follower_pos,leader_pos)),
            np.r_[follower_fit,leader_fit], np.r_[follower_feasible,leader_feasible])
        best_feasible = bool(np.r_[follower_feasible,leader_feasible][np.argmin(np.r_[follower_fit,leader_fit])])
        convergence.append(best_fitness)
        # Initialization is iteration 1, matching the original MATLAB source.
        for iteration in range(2, iterations + 1):
            coefficient_b, coefficient_a = (2 - iteration / iterations, 1 - iteration / iterations)
            progress = iteration / iterations
            bonus = 0
            follower_metric, trained = follower_network.update(follower_archive, iteration, follower_train_rng)
            record_gate_stats(follower_stats, follower_network, follower_metric, iteration)
            follower_stats['training_events'] += trained
            # Generate the same provisional batch chain before any score is known.
            # Protection controls commitment only, after all selected rows return.
            evaluation_state = getattr(evaluate, 'evaluation_state', None)
            can_batch = (not greedy_follower and callable(getattr(evaluate, 'evaluate_batch', None)) and callable(evaluation_state))
            if can_batch:
                used, budget = evaluation_state()
                can_batch = budget - used >= follower_count
            if can_batch:
                old_fitnesses = follower_fit.copy()
                committed_positions = follower_pos.copy()
                old_feasible = follower_feasible.copy()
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
                    candidates = _replace_explore(candidates, local_explore, elite_pos, progress,
                        explore_rng, lower_bound, upper_bound)
                    features = build_pair_features(candidates, old_position, best_position, lower_bound,
                        span, progress, scene_features, scene_statistics, old_fitnesses[i])
                    if follower_active:
                        selected, by_network = follower_network.select(features, selection_archive,
                            follower_metric, follower_rng,global_fitness=best_fitness,global_feasible=best_feasible)
                    else:
                        follower_rng.random()
                        selected, by_network = int(follower_rng.integers(len(candidates))), False
                        follower_network.remember_random(features,selected,global_fitness=best_fitness,global_feasible=best_feasible)
                    if audit is not None:
                        audit('follower', iteration, i, candidates, features, follower_network,
                              selected, by_network, old_fitnesses[i], evaluate, reference_position=old_position, comparison_position=old_position)
                    selections.append((features[selected].copy(), follower_network.predict_score(features[selected]), by_network, follower_network.last_choice))
                    follower_pos[i] = candidates[selected].copy()
                    selection_archive.count = min(selection_archive.count + 1, len(selection_archive.X))
                selected_fitnesses = evaluate_rows(follower_pos, evaluate)
                selected_feasible = _evaluated_flags(evaluated_feasibility,follower_pos)
                for i, (selected_features, predicted_score, by_network, choice) in enumerate(selections):
                    selected_fitness = selected_fitnesses[i]
                    improved = selected_fitness < old_fitnesses[i]
                    label = _record_label(follower_stats,improved,selected_feasible[i],feasible_labels)
                    count_selected(follower_stats, label, by_network)
                    gain=follower_network.feedback(predicted_score,label,choice,selected_fitness,bool(selected_feasible[i]))
                    follower_archive.add(selected_features,float(label),gain)
                    elite_fit, elite_pos = _update_feasible_elite(elite_fit,elite_pos,follower_pos[i:i+1],
                        selected_fitnesses[i:i+1],selected_feasible[i:i+1])
                    if protect_feasible and old_feasible[i] and not selected_feasible[i]:
                        follower_pos[i] = committed_positions[i]
                        follower_fit[i] = old_fitnesses[i]
                        follower_feasible[i] = old_feasible[i]
                        diagnostics['feasibility_rejections'] += 1
                    else:
                        follower_fit[i] = selected_fitness
                        follower_feasible[i] = selected_feasible[i]
            else:
                # Generate/select follower moves using this version's own rule.
                for i in range(follower_count):
                    leader_index = (i + 1) % leader_count
                    old_position, old_fitness = (follower_pos[i].copy(), follower_fit[i])
                    previous = follower_pos[i - 1] if i > 0 else leader_pos[leader_index]
                    by_network = None
                    candidates = make_follower_candidates(old_position, previous, leader_pos[leader_index],
                        leader_pos, coefficient_a, lower_bound, upper_bound, rng)
                    candidates = _replace_explore(candidates, local_explore, elite_pos, progress,
                        explore_rng, lower_bound, upper_bound)
                    features = build_pair_features(candidates, old_position, best_position, lower_bound,
                        span, progress, scene_features, scene_statistics, old_fitness)
                    if follower_active:
                        selected, by_network = follower_network.select(features, follower_archive,
                            follower_metric, follower_rng,global_fitness=best_fitness,global_feasible=best_feasible)
                    else:
                        follower_rng.random()
                        selected, by_network = int(follower_rng.integers(len(candidates))), False
                        follower_network.remember_random(features,selected,global_fitness=best_fitness,global_feasible=best_feasible)
                    if audit is not None:
                        audit('follower', iteration, i, candidates, features, follower_network,
                              selected, by_network, old_fitness, evaluate, reference_position=old_position, comparison_position=old_position)
                    predicted_score = follower_network.predict_score(features[selected])
                    selected_fitness = evaluate(candidates[selected])
                    selected_feasible = _evaluated_flags(evaluated_feasibility,candidates[selected:selected+1])[0]
                    selected_position = candidates[selected].copy()
                    improved = selected_fitness < old_fitness
                    label = _record_label(follower_stats,improved,selected_feasible,feasible_labels)
                    count_selected(follower_stats, label, by_network)
                    gain=follower_network.feedback(predicted_score,label,follower_network.last_choice,selected_fitness,bool(selected_feasible))
                    follower_archive.add(features[selected],float(label),gain)
                    elite_fit, elite_pos = _update_feasible_elite(elite_fit,elite_pos,selected_position[None],
                        np.array([selected_fitness]),np.array([selected_feasible]))
                    if protect_feasible and follower_feasible[i] and not selected_feasible:
                        diagnostics['feasibility_rejections'] += 1
                    elif not greedy_follower or improved:
                        follower_pos[i], follower_fit[i] = (selected_position, selected_fitness)
                        follower_feasible[i] = selected_feasible
                    else:
                        diagnostics['follower_rejections'] += 1
            for i in range(follower_count):
                leader_index = (i + 1) % leader_count
                if follower_fit[i] < leader_fit[leader_index]:
                    old_position, old_fitness = (leader_pos[leader_index].copy(), leader_fit[leader_index])
                    leader_pos[leader_index], leader_fit[leader_index] = (follower_pos[i],
                        follower_fit[i])
                    follower_pos[i], follower_fit[i] = (old_position, old_fitness)
                    follower_feasible[i],leader_feasible[leader_index] = leader_feasible[leader_index],follower_feasible[i]
            for positions,values,flags in ((follower_pos,follower_fit,follower_feasible),(leader_pos,leader_fit,leader_feasible)):
                index=int(np.argmin(values))
                if values[index]<best_fitness:
                    best_fitness,best_position,best_feasible=float(values[index]),positions[index].copy(),bool(flags[index])
            # Leaders independently generate five candidates each.
            leader_metric, trained = leader_network.update(leader_archive, iteration, leader_train_rng)
            record_gate_stats(leader_stats, leader_network, leader_metric, iteration)
            leader_stats['training_events'] += trained
            for i in range(leader_count):
                candidates = np.vstack([make_leader_candidate(leader_pos[i], best_position,
                    coefficient_b, lower_bound, upper_bound, rng) for _ in range(5)])
                features = build_pair_features(candidates, leader_pos[i], best_position, lower_bound,
                    span, progress, scene_features, scene_statistics, best_fitness)
                by_network = None
                if leader_active:
                    selected, by_network = leader_network.select(features, leader_archive, leader_metric,
                        leader_rng,global_fitness=best_fitness,global_feasible=best_feasible)
                else:
                    leader_rng.random()
                    selected, by_network = int(leader_rng.integers(len(candidates))), False
                    leader_network.remember_random(features,selected,global_fitness=best_fitness,global_feasible=best_feasible)
                if audit is not None:
                    audit('leader', iteration, i, candidates, features, leader_network,
                          selected, by_network, best_fitness, evaluate, reference_position=leader_pos[i], comparison_position=best_position)
                predicted_score = leader_network.predict_score(features[selected])
                candidate_fit = evaluate(candidates[selected])
                selected_feasible = _evaluated_flags(evaluated_feasibility,candidates[selected:selected+1])[0]
                candidate = candidates[selected].copy()
                improved_global = candidate_fit < best_fitness
                label = _record_label(leader_stats,improved_global,selected_feasible,feasible_labels)
                count_selected(leader_stats, label, by_network)
                gain=leader_network.feedback(predicted_score,label,leader_network.last_choice,candidate_fit,bool(selected_feasible))
                leader_archive.add(features[selected],float(label),gain)
                elite_fit, elite_pos = _update_feasible_elite(elite_fit,elite_pos,candidate[None],
                    np.array([candidate_fit]),np.array([selected_feasible]))
                if improved_global:
                    if protect_feasible and leader_feasible[i] and not best_feasible:
                        diagnostics['leader_feasibility_rejections'] += 1
                    else:
                        leader_fit[i], leader_pos[i] = (best_fitness, best_position.copy())
                        leader_feasible[i] = best_feasible
                    best_fitness, best_position, best_feasible = (candidate_fit, candidate, bool(selected_feasible))
            # Re-evaluate the population and quadratic interpolation candidates.
            population = np.vstack((follower_pos, leader_pos))
            if reuse_fitness:
                population_fitness = np.r_[follower_fit, leader_fit].copy()
            else:
                population_fitness = evaluate_rows(population, evaluate)
                diagnostics['population_rechecks'] += population_size
            interpolated = quadratic_interpolation(population, population_fitness, best_position,
                best_fitness, lower_bound, upper_bound)
            interpolated_fitness = evaluate_rows(interpolated, evaluate)
            interpolated_flags = _evaluated_flags(evaluated_feasibility,interpolated)
            elite_fit, elite_pos = _update_feasible_elite(elite_fit,elite_pos,interpolated,interpolated_fitness,interpolated_flags)
            index=int(np.argmin(interpolated_fitness))
            if interpolated_fitness[index]<best_fitness:
                best_fitness,best_position,best_feasible=float(interpolated_fitness[index]),interpolated[index].copy(),bool(interpolated_flags[index])
            diagnostics['population_feasible_counts'].append(int(follower_feasible.sum()+leader_feasible.sum()))
            convergence.append(best_fitness)
            if early_stop:
                previous=convergence[-2]
                gain=(previous-best_fitness)/max(abs(previous),1e-12)
                stalled_rounds=0 if gain>=1e-4 else stalled_rounds+1
                if iteration>=20 and stalled_rounds>=10 and best_feasible:
                    diagnostics.update(stopped_early=True,early_stop_iteration=iteration,early_stop_reason='10_round_relative_gain_below_1e-4')
                    break
    finally:
        diagnostics['explore_rng_after'] = deepcopy(explore_rng.bit_generator.state)
        if local_explore is not None:
            diagnostics['geometric_explore_generated']=getattr(local_explore,'generated',None)
            diagnostics['geometric_explore_bound_fallbacks']=getattr(local_explore,'bound_fallbacks',None)
        if 'follower_feasible' in locals() and 'leader_feasible' in locals():
            diagnostics['final_population_positions']=np.vstack((follower_pos,leader_pos)).copy()
            diagnostics['final_population_fitness']=np.r_[follower_fit,leader_fit].copy()
            diagnostics['final_population_feasible']=np.r_[follower_feasible,leader_feasible].copy()
        diagnostics['random_stream_states_after']={name:deepcopy(stream.bit_generator.state) for name,stream in
            (('follower_select',follower_rng),('leader_select',leader_rng),('follower_train',follower_train_rng),('leader_train',leader_train_rng))}
        diagnostics.update(scene_statistics)
        counters = getattr(scene_features, 'stats', {})
        for key in ('scene_terrain_samples', 'scene_distance_queries',
                    'scene_gpu_height_calls', 'scene_cpu_height_calls',
                    'scene_gpu_distance_calls', 'scene_cpu_distance_calls'):
            diagnostics[key] = counters.get(key, 0) - initial_scene_counters.get(key, 0)
        # Geometry helpers include transfers internally; separate transfer time
        # is unavailable without changing those protected numerical routines.
        gpu_calls = diagnostics['scene_gpu_height_calls'] + diagnostics['scene_gpu_distance_calls']
        diagnostics['scene_gpu_transfer_seconds'] = None if gpu_calls else 0.
        finalize_stats(follower_stats, follower_archive, follower_network)
        finalize_stats(leader_stats, leader_archive, leader_network)
        for key in ('network_selection_count', 'random_selection_count', 'training_events'):
            diagnostics[key] = follower_stats[key] + leader_stats[key]
        metric_name = 'mean_prequential_balanced_accuracy'
        metrics = np.array([follower_stats[metric_name], leader_stats[metric_name]])
        diagnostics[metric_name] = float(np.mean(metrics[np.isfinite(metrics)])) if np.any(np.isfinite(metrics)) else np.nan
        diagnostics['selected_improvement_rate'] = (follower_stats['selected_improvements'] + leader_stats['selected_improvements']) / max(1,
            follower_stats['selected_candidates'] + leader_stats['selected_candidates'])
        diagnostics['archive_count'] = follower_archive.count + leader_archive.count


def _evaluated_flags(callback,positions):
    flags=np.asarray(callback(np.asarray(positions)))
    if flags.dtype.kind!='b' or flags.shape!=(len(positions),):
        raise ValueError('Evaluated feasibility must be a boolean per previously evaluated row')
    return flags


def _record_label(stats,improved,feasible,feasible_labels):
    improved,feasible=bool(improved),bool(feasible)
    label=improved and (feasible or not feasible_labels)
    stats['fitness_improvements']+=int(improved)
    stats['feasible_fitness_improvements']+=int(improved and feasible)
    stats['infeasible_fitness_improvements']+=int(improved and not feasible)
    stats['positive_labels']+=int(label)
    stats['infeasible_positive_labels']+=int(label and not feasible)
    return label



def _update_feasible_elite(value,position,positions,values,flags):
    indices=np.flatnonzero(flags)
    if len(indices):
        i=indices[np.argmin(values[indices])]
        if values[i]<value:return float(values[i]),positions[i].copy()
    return value,position


def _replace_explore(candidates,builder,elite,progress,rng,lo,hi):
    # Preserve all original search RNG draws, replacing only candidate index2.
    if builder is None or elite is None:return candidates
    proposal=np.asarray(builder(elite.copy(),progress,rng))
    if proposal.shape!=lo.shape or proposal.dtype.kind not in 'iuf' or not np.isfinite(proposal).all() or np.any(proposal<lo) or np.any(proposal>hi):
        raise ValueError('Invalid geometric explore candidate')
    candidates=candidates.copy();candidates[2]=proposal
    return candidates
