"""NumPy tanh networks and archives, with the MATLAB gradients unchanged."""
import numpy as np


class Archive:
    """Fixed-capacity ring; only evaluated selected candidates enter training."""
    def __init__(self, input_size, output_size=1, capacity=2400):
        self.X = np.zeros((capacity, input_size))
        self.y = np.zeros((capacity, output_size))
        self.count, self.next = 0, 0

    def add(self, features, target):
        features, target = np.asarray(features), np.asarray(target)
        if not (np.all(np.isfinite(features)) and np.all(np.isfinite(target))):
            return
        self.X[self.next], self.y[self.next] = features, target
        self.next = (self.next + 1) % len(self.X)
        self.count = min(self.count + 1, len(self.X))

    def values(self):
        return self.X[:self.count], self.y[:self.count]


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))


def balanced_indices(labels, count, rng):
    labels = np.asarray(labels).ravel()
    positive, negative = np.flatnonzero(labels >= .5), np.flatnonzero(labels < .5)
    if len(positive) == 0 or len(negative) == 0:
        return rng.integers(len(labels), size=count)
    indices = np.r_[rng.choice(positive, count // 2, replace=True),
                    rng.choice(negative, count - count // 2, replace=True)]
    return indices[rng.permutation(count)]


def archive_split(count):
    indices = np.arange(count)
    validation = (indices + 1) % 5 == 0
    return indices[~validation], indices[validation]




def gated_probability(metric, gain=False):
    if gain:
        return min(.9, metric) if np.isfinite(metric) and metric > 0 else 0.0
    if not np.isfinite(metric) or metric < .55:
        return 0.0
    return min(.9, max(0.0, (metric - .55) / (.75 - .55)))


class PairNetwork:
    """Input -> tanh hidden -> scalar logit or gain; SGD uses joint clipping."""
    def __init__(self, input_size, hidden_size, rng):
        self.W1 = rng.normal(size=(input_size, hidden_size)) * np.sqrt(2 / input_size)
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.normal(size=(hidden_size, 1)) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros(1)
        self.trained = False

    def forward(self, features):
        hidden = np.tanh(features @ self.W1 + self.b1)
        return hidden @ self.W2 + self.b2

    def _apply_gradient(self, features, hidden, delta, learning_rate=.02):
        grad_w2 = hidden.T @ delta + 1e-4 * self.W2
        grad_b2 = delta.sum(axis=0)
        grad_z = (delta @ self.W2.T) * (1 - hidden ** 2)
        grad_w1 = features.T @ grad_z + 1e-4 * self.W1
        grad_b1 = grad_z.sum(axis=0)
        norm = np.sqrt(sum(np.sum(g ** 2) for g in (grad_w1, grad_b1, grad_w2, grad_b2)))
        factor = min(1, 5 / max(norm, np.finfo(float).eps))
        self.W1 -= learning_rate * factor * grad_w1
        self.b1 -= learning_rate * factor * grad_b1
        self.W2 -= learning_rate * factor * grad_w2
        self.b2 -= learning_rate * factor * grad_b2

    def accuracy(self, archive, count, rng):
        features, targets = archive.values()
        if not len(features):
            return np.nan
        indices = balanced_indices(targets, count, rng)
        return float(np.mean((sigmoid(self.forward(features[indices])) >= .5) == (targets[indices] >= .5)))

    def held_out_gain_skill(self, archive):
        features, targets = archive.values()
        _, validation_indices = archive_split(len(features))
        if len(validation_indices) < 2:
            return np.nan
        target = targets[validation_indices]
        prediction = self.forward(features[validation_indices])
        denominator = np.sum((target - target.mean()) ** 2)
        if not np.all(np.isfinite(prediction)) or denominator <= 1e-12:
            return np.nan
        return float(1 - np.sum((prediction - target) ** 2) / denominator)

    def train(self, archive, rng, gain=False):
        features, targets = archive.values()
        train_indices, _ = archive_split(len(features))
        for _ in range(10):
            if gain:
                indices = rng.choice(train_indices, 128, replace=True)
            else:
                indices = balanced_indices(targets, 128, rng)
            batch, target = features[indices], targets[indices]
            hidden = np.tanh(batch @ self.W1 + self.b1)
            prediction = hidden @ self.W2 + self.b2
            if not gain:
                prediction = sigmoid(prediction)
            delta = (prediction - target) / target.size
            self._apply_gradient(batch, hidden, delta)
        self.trained = True
        return self.held_out_gain_skill(archive) if gain else self.accuracy(archive, 128, rng)

    def update(self, archive, iteration, rng, gain=False, enabled=True):
        if not enabled or archive.count < 60:
            return np.nan, 0
        trained = 0
        if iteration % 5 == 0:
            metric = self.train(archive, rng, gain)
            trained = 1
        elif gain:
            metric = self.held_out_gain_skill(archive) if self.trained else np.nan
        else:
            # The source may gate an untrained initial classifier off its
            # archive accuracy before the first scheduled training event.
            metric = self.accuracy(archive, 96, rng)
        return metric, trained

    def select(self, features, archive, metric, rng, gain=False, bonus=0):
        probability = 0.0
        if archive.count >= 60 and (self.trained or not gain):
            probability = gated_probability(metric, gain)
        by_network = rng.random() < probability
        if by_network:
            scores = self.forward(features).ravel()
            if not gain:
                scores = sigmoid(scores)
                if bonus > 0:
                    scores[2] += bonus
            if np.all(np.isfinite(scores)):
                return int(np.argmax(scores)), True
            by_network = False
        return int(rng.integers(len(features))), by_network
