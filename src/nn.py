"""
Milestone 4: Layer library and optimizer, built entirely on top of
tensor_engine.Tensor -- no numpy gradient math outside of what Tensor's
ops already provide. This is what turns "an autodiff engine" into
"something you can actually define and train a network with."
"""
import numpy as np
from src.tensor_engine import Tensor


class Linear:
    def __init__(self, in_features, out_features, seed=None):
        rng = np.random.default_rng(seed)
        # He initialization -- reasonable default for ReLU networks
        scale = np.sqrt(2.0 / in_features)
        self.W = Tensor(rng.standard_normal((in_features, out_features)) * scale)
        self.b = Tensor(np.zeros((1, out_features)))

    def __call__(self, x):
        return x.matmul(self.W) + self.b

    def parameters(self):
        return [self.W, self.b]


class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x) if not isinstance(layer, str) else getattr(x, layer)()
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            if hasattr(layer, "parameters"):
                params.extend(layer.parameters())
        return params


class ReLU:
    def __call__(self, x):
        return x.relu()

    def parameters(self):
        return []


class SGD:
    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()
