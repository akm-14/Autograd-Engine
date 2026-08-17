"""
Milestone 3: Tensor-level autograd engine.

The scalar engine (Milestone 1) proves the reverse-mode autodiff mechanism
is correct, but training a real network on scalar Value objects one-at-a-
time is far too slow (no vectorization). This module re-implements the
SAME graph-construction + backward-pass idea, but operating on numpy
arrays instead of individual floats -- this is what turns "an autodiff
demo" into "a framework you could actually train something with."

Same core idea as scalar_engine.py: every op returns a new Tensor carrying
a `_backward` closure that knows how to route the incoming gradient (now
an array, not a scalar) back to its inputs -- including handling numpy
broadcasting correctly, which is the main extra complexity vs. the scalar
version (a bias vector broadcast across a batch needs its incoming
gradient SUMMED back down to its original shape, not just passed through).
"""
import numpy as np


class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @staticmethod
    def _unbroadcast(grad, shape):
        """Sum a broadcasted gradient back down to the original (pre-broadcast) shape."""
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)
        for i, dim in enumerate(shape):
            if dim == 1 and grad.shape[i] != 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += Tensor._unbroadcast(out.grad, self.data.shape)
            other.grad += Tensor._unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += Tensor._unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += Tensor._unbroadcast(self.data * out.grad, other.data.shape)
        out._backward = _backward
        return out

    def matmul(self, other):
        out = Tensor(self.data @ other.data, (self, other), "matmul")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), "ReLU")

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def sum(self):
        out = Tensor(self.data.sum(), (self,), "sum")

        def _backward():
            self.grad += np.ones_like(self.data) * out.grad
        out._backward = _backward
        return out

    def softmax_cross_entropy(self, labels):
        """
        Fused softmax + cross-entropy, computed together deliberately (not
        softmax().log().mul(...) chained through separate ops) -- the
        combined gradient (softmax_probs - one_hot_labels) is a well-known
        simplification that's both more numerically stable AND simpler to
        backprop through than composing the two ops naively. labels: int
        array of shape (batch,).
        """
        shifted = self.data - self.data.max(axis=1, keepdims=True)  # numerical stability
        exp_scores = np.exp(shifted)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

        n = self.data.shape[0]
        correct_logprobs = -np.log(probs[np.arange(n), labels] + 1e-12)
        loss_val = correct_logprobs.mean()

        out = Tensor(loss_val, (self,), "softmax_xent")

        def _backward():
            dscores = probs.copy()
            dscores[np.arange(n), labels] -= 1
            dscores /= n
            self.grad += dscores * out.grad
        out._backward = _backward
        return out, probs

    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)

        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op={self._op})"
