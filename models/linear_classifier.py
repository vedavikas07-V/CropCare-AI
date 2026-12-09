"""Small NumPy-only linear classifier components used by the trained checkpoint."""
import numpy as np


class FeatureScaler:
    def fit(self, features):
        features = np.asarray(features, dtype=np.float32)
        self.mean_ = features.mean(axis=0)
        scale = features.std(axis=0)
        self.scale_ = np.where(scale < 1e-7, 1.0, scale).astype(np.float32)
        return self

    def transform(self, features):
        return (np.asarray(features, dtype=np.float32) - self.mean_) / self.scale_


class LinearClassifier:
    """Multiclass linear softmax classifier, trained with deterministic full-batch descent."""
    def __init__(self, epochs=350, learning_rate=0.1, regularization=0.001):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.regularization = regularization

    def fit(self, features, labels, class_count):
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64)
        self.classes_ = np.arange(class_count, dtype=np.int64)
        self.coef_ = np.zeros((class_count, x.shape[1]), dtype=np.float32)
        self.intercept_ = np.zeros(class_count, dtype=np.float32)
        rows = np.arange(len(y))
        for epoch in range(self.epochs):
            scores = x @ self.coef_.T + self.intercept_
            scores -= scores.max(axis=1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            probabilities[rows, y] -= 1.0
            gradient_w = probabilities.T @ x / len(y) + self.regularization * self.coef_
            gradient_b = probabilities.mean(axis=0)
            rate = self.learning_rate * (1.0 - 0.85 * epoch / max(1, self.epochs - 1))
            self.coef_ -= rate * gradient_w
            self.intercept_ -= rate * gradient_b
        return self

    def decision_function(self, features):
        x = np.asarray(features, dtype=np.float32)
        return x @ self.coef_.T + self.intercept_
