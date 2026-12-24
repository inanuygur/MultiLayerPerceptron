"""Fully connected network with softmax output, backpropagation and SGD with momentum.

After Haykin, "Neural Networks: A Comprehensive Foundation", chapter 4.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

Gradients = list[tuple[np.ndarray, np.ndarray]]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic function that never exponentiates a large positive number."""
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0, e) / (1.0 + e)


def log_softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise log of the softmax."""
    shifted = z - z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax; subtracting the maximum prevents overflow."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# Each entry is (function, derivative expressed through the function's output).
ACTIVATIONS: dict[str, tuple[Callable, Callable]] = {
    "sigmoid": (sigmoid, lambda a: a * (1.0 - a)),
    "tanh": (np.tanh, lambda a: 1.0 - a * a),
    "relu": (lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(a.dtype)),
}


class MLP:
    """Multilayer perceptron of arbitrary depth with a softmax cross-entropy output."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        activation: str = "sigmoid",
        seed: int | None = None,
        dtype: type = np.float32,
    ) -> None:
        if len(layer_sizes) < 2 or any(n < 1 for n in layer_sizes):
            raise ValueError("layer_sizes needs at least two positive entries")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        self.layer_sizes = [int(n) for n in layer_sizes]
        self.activation = activation
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i, (n_in, n_out) in enumerate(zip(self.layer_sizes, self.layer_sizes[1:])):
            # He for layers feeding a ReLU, Xavier (Glorot) otherwise.
            if activation == "relu" and i < len(self.layer_sizes) - 2:
                std = np.sqrt(2.0 / n_in)
            else:
                std = np.sqrt(2.0 / (n_in + n_out))
            self.weights.append((rng.standard_normal((n_in, n_out)) * std).astype(dtype))
            self.biases.append(np.zeros(n_out, dtype=dtype))
        self._activations: list[np.ndarray] = []
        self._probs: np.ndarray | None = None

    @property
    def n_layers(self) -> int:
        """Number of weight layers."""
        return len(self.weights)

    def _logits(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        f = ACTIVATIONS[self.activation][0]
        activations = [np.asarray(x, dtype=self.weights[0].dtype)]
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(f(activations[-1] @ w + b))
        return activations[-1] @ self.weights[-1] + self.biases[-1], activations

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Return class probabilities for a batch and cache what backward needs."""
        logits, self._activations = self._logits(x)
        self._probs = softmax(logits)
        return self._probs

    def backward(self, labels: np.ndarray) -> Gradients:
        """Gradients of the mean cross-entropy of the last forward batch, per layer."""
        if self._probs is None:
            raise RuntimeError("call forward before backward")
        derivative = ACTIVATIONS[self.activation][1]
        delta = self._probs.copy()
        delta[np.arange(len(labels)), labels] -= 1.0
        delta /= len(labels)
        grads: Gradients = []
        for i in range(self.n_layers - 1, -1, -1):
            a = self._activations[i]
            grads.append((a.T @ delta, delta.sum(axis=0)))
            if i > 0:
                delta = (delta @ self.weights[i].T) * derivative(a)
        return grads[::-1]

    def loss(self, x: np.ndarray, labels: np.ndarray) -> float:
        """Mean cross-entropy, computed from logits so it stays finite."""
        logits, _ = self._logits(x)
        return float(-log_softmax(logits)[np.arange(len(labels)), labels].mean())

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Most probable class for each row."""
        return self._logits(x)[0].argmax(axis=1)

    def save(self, path: str | Path) -> None:
        """Write architecture and parameters to an npz file."""
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays |= {f"b{i}": b for i, b in enumerate(self.biases)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            np.savez(
                f,
                layer_sizes=np.array(self.layer_sizes),
                activation=np.array(self.activation),
                **arrays,
            )

    @classmethod
    def load(cls, path: str | Path) -> MLP:
        """Rebuild a network written by save."""
        with np.load(path, allow_pickle=False) as data:
            model = cls(data["layer_sizes"].tolist(), str(data["activation"]))
            for name, params in (("w", model.weights), ("b", model.biases)):
                for i, current in enumerate(params):
                    stored = data[f"{name}{i}"]
                    if stored.shape != current.shape:
                        raise ValueError(f"{name}{i} has shape {stored.shape} in {path}")
                    params[i] = stored
        return model


class SGD:
    """Mini-batch gradient descent with momentum, optionally set per layer.

    v = momentum * v - lr * gradient; parameter += v
    """

    def __init__(
        self,
        model: MLP,
        lr: float | Sequence[float] = 0.1,
        momentum: float | Sequence[float] = 0.9,
    ) -> None:
        self.model = model
        self.lr = self._per_layer(lr, "lr")
        self.momentum = self._per_layer(momentum, "momentum")
        self.velocity = [
            (np.zeros_like(w), np.zeros_like(b)) for w, b in zip(model.weights, model.biases)
        ]

    def _per_layer(self, value: float | Sequence[float], name: str) -> list[float]:
        values = [float(v) for v in np.atleast_1d(value)]
        if len(values) == 1:
            values *= self.model.n_layers
        if len(values) != self.model.n_layers:
            raise ValueError(f"{name} needs 1 or {self.model.n_layers} values, got {len(values)}")
        return values

    def step(self, grads: Gradients) -> None:
        """Update the model's parameters in place."""
        for i, (layer_grads, velocity) in enumerate(zip(grads, self.velocity)):
            params = (self.model.weights[i], self.model.biases[i])
            for param, grad, v in zip(params, layer_grads, velocity):
                v *= self.momentum[i]
                v -= self.lr[i] * grad
                param += v
