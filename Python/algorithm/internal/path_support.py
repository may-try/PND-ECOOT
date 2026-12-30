"""Candidate features and network support for the path optimizer."""

from time import perf_counter
import numpy as np
from ..common import bound_position
from ..networks import PairNetwork as _PairNetwork
from ..networks import balanced_indices, gated_probability, sigmoid


def build_basic_pair_features(candidates, reference, best, lower_bound, span, progress,
                        scene_features=None, scene_statistics=None):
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
    if scene_features is not None:
        width = scene_feature_width(scene_features)
        started = perf_counter()
        try:
            extra = np.asarray(scene_features(candidates.copy(), reference.copy()))
        finally:
            if scene_statistics is not None:
                scene_statistics['scene_feature_computations'] += 1
                scene_statistics['scene_candidates_processed'] += len(candidates)
                scene_statistics['scene_feature_seconds'] += perf_counter() - started
        if (extra.shape != (len(candidates), width) or extra.dtype.kind not in 'iuf'
                or not np.isfinite(extra).all()):
            raise ValueError('scene_features must return a finite real (n, width) array')
        features = np.column_stack((features, extra))
    return features


def _random_coefficients(rng, dimension):
    if rng.random() < 0.5:
        return (-1 + 2 * rng.random(), rng.random())
    return (-1 + 2 * rng.random(dimension), rng.random(dimension))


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


def scene_feature_width(builder):
    if builder is None:
        return 0
    if not callable(builder):
        raise TypeError('scene_features must be callable')
    width = getattr(builder, 'width', None)
    if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError('scene_features.width must be a positive integer')
    return int(width)


def build_pair_features(candidates, reference, best, lower_bound, span, progress,
                        scene_features, scene_statistics, comparison_fitness):
    if not bool(getattr(scene_features, 'complete_pair_features', False)):
        return build_basic_pair_features(candidates, reference, best, lower_bound, span,
                                    progress, scene_features, scene_statistics)
    started = perf_counter()
    try:
        features = np.asarray(scene_features(candidates.copy(), reference.copy(),
            best=best.copy(), lower_bound=lower_bound.copy(), span=span.copy(),
            progress=progress, comparison_fitness=comparison_fitness))
    finally:
        scene_statistics['scene_feature_computations'] += 1
        scene_statistics['scene_candidates_processed'] += len(candidates)
        scene_statistics['scene_feature_seconds'] += perf_counter() - started
    if (features.shape != (len(candidates), scene_features.width) or
            features.dtype.kind not in 'iuf' or not np.isfinite(features).all()):
        raise ValueError('Complete node features must be finite real (n, width) arrays')
    return features


def _validate_initial(rows, values, n, lower, upper):
    rows, values = np.asarray(rows), np.asarray(values)
    if (rows.shape != (n, len(lower)) or values.shape != (n,) or
        rows.dtype.kind not in 'iuf' or values.dtype.kind not in 'iuf' or
        not np.isfinite(rows).all() or not np.isfinite(values).all() or
        np.any(rows < lower-1e-10) or np.any(rows > upper+1e-10)):
        raise ValueError('Initializer returned invalid positions or fitness')


def initialize_stats(iterations):
    stats = {key: 0 for key in ('network_selection_count', 'random_selection_count', 'training_events',
        'selected_candidates', 'selected_improvements')}
    stats['prequential_balanced_accuracy'] = np.full(iterations, np.nan)
    stats['gate_probability'] = np.zeros(iterations)
    stats['prequential_positive_count'] = np.zeros(iterations, dtype=int)
    stats['prequential_negative_count'] = np.zeros(iterations, dtype=int)
    return stats


def count_selected(stats, improved, by_network=None):
    stats['selected_candidates'] += 1
    stats['selected_improvements'] += int(improved)
    if by_network is not None:
        stats['network_selection_count' if by_network else 'random_selection_count'] += 1


def record_gate_stats(stats, network, metric, iteration):
    # One snapshot per role per iteration; later labels cannot change this gate.
    index = iteration - 1
    stats['prequential_balanced_accuracy'][index] = metric
    stats['gate_probability'][index] = network.gate_probability(metric)
    positive, negative = network.class_counts()
    stats['prequential_positive_count'][index] = positive
    stats['prequential_negative_count'][index] = negative


def finalize_stats(stats, archive, network):
    stats['prequential_window_count'] = network.validation_count
    stats['prequential_total_count'] = network.validation_total
    positive, negative = network.class_counts()
    stats['final_prequential_positive_count'] = positive
    stats['final_prequential_negative_count'] = negative
    stats['final_prequential_balanced_accuracy'] = network.balanced_accuracy()
    values = stats['prequential_balanced_accuracy']
    finite = values[np.isfinite(values)]
    stats['mean_prequential_balanced_accuracy'] = float(finite.mean()) if len(finite) else np.nan
    stats['selected_improvement_rate'] = stats['selected_improvements'] / max(1, stats['selected_candidates'])
    stats['archive_count'] = archive.count


class _PrequentialNetwork(_PairNetwork):
    """Same binary network/SGD, with a separate ring of pre-label predictions.

    Scores are never recomputed after training. This evaluates the recent online
    prediction procedure, not a fixed model on a permanent independent test set.
    """
    WINDOW_CAPACITY = 2400
    MIN_CLASS_COUNT = 10

    def __init__(self, input_size, hidden_size, rng):
        super().__init__(input_size, hidden_size, rng)
        self.validation_scores = np.zeros(self.WINDOW_CAPACITY)
        self.validation_labels = np.zeros(self.WINDOW_CAPACITY, dtype=bool)
        self.validation_count = 0
        self.validation_next = 0
        self.validation_total = 0

    def predict_score(self, features):
        if not self.trained:
            return np.nan
        logits = self.forward(np.asarray(features).reshape(1, -1))
        if not np.all(np.isfinite(logits)):
            return np.nan
        return float(sigmoid(logits).item())

    def observe(self, score, label):
        # A failed/budget-interrupted objective never reaches this method.
        if not self.trained or not np.isfinite(score) or not 0 <= score <= 1:
            return False
        if label not in (False, True):
            return False
        self.validation_scores[self.validation_next] = score
        self.validation_labels[self.validation_next] = bool(label)
        self.validation_next = (self.validation_next + 1) % self.WINDOW_CAPACITY
        self.validation_count = min(self.validation_count + 1, self.WINDOW_CAPACITY)
        self.validation_total += 1
        return True

    def class_counts(self):
        positive = int(np.count_nonzero(self.validation_labels[:self.validation_count]))
        return positive, self.validation_count - positive

    def balanced_accuracy(self):
        positive, negative = self.class_counts()
        if not self.trained or min(positive, negative) < self.MIN_CLASS_COUNT:
            return np.nan
        labels = self.validation_labels[:self.validation_count]
        predicted = self.validation_scores[:self.validation_count] >= .5
        tpr = np.count_nonzero(predicted & labels) / positive
        tnr = np.count_nonzero(~predicted & ~labels) / negative
        return float(.5 * (tpr + tnr))

    def gate_probability(self, metric):
        return gated_probability(metric) if self.trained else 0.0

    def train(self, archive, rng):
        features, targets = archive.values()
        for _ in range(10):
            indices = balanced_indices(targets, 128, rng)
            batch, target = features[indices], targets[indices]
            hidden = np.tanh(batch @ self.W1 + self.b1)
            prediction = sigmoid(hidden @ self.W2 + self.b2)
            self._apply_gradient(batch, hidden, (prediction - target) / target.size)
        self.trained = True

    def update(self, archive, iteration, rng):
        trained = 0
        if archive.count >= 60 and iteration % 5 == 0:
            self.train(archive, rng)
            trained = 1
        # Training never rewrites earlier scores or evaluates archive accuracy.
        return self.balanced_accuracy(), trained

    def select(self, features, archive, metric, rng):
        # metric is frozen at the start of this role's iteration.
        probability = self.gate_probability(metric) if archive.count >= 60 else 0.0
        if rng.random() < probability:
            logits = self.forward(features).ravel()
            if np.all(np.isfinite(logits)):
                return int(np.argmax(sigmoid(logits))), True
        return int(rng.integers(len(features))), False


class _ReliableNetwork(_PrequentialNetwork):
    def update(self, archive, iteration, rng):
        metric, trained = super().update(archive, iteration, rng)
        if archive.count >= 60:
            _, targets = archive.values()
            # The old implementation sampled 128 after training, 96 otherwise.
            # Index draws only: no archive prediction is used as reliability.
            balanced_indices(targets, 128 if trained else 96, rng)
        return metric, trained
