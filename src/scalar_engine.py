"""
Milestone 1: Scalar-level automatic differentiation engine.

Every operation (add, mul, pow, relu, tanh, exp, log) builds a node in a
computational graph and records its OWN backward function -- a local
gradient rule wired to its inputs. Value.backward() then does a topological
sort of the graph and applies reverse-mode automatic differentiation:
walk from the output back to every leaf, accumulating dL/dx at each node
via the chain rule.

This is the actual mechanism behind `.backward()` in PyTorch/TensorFlow --
scaled down to scalars so the graph construction and traversal logic is
visible and auditable, instead of hidden inside a C++ kernel.
"""
import math


class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None   # local gradient rule, set per-op below
        self._prev = set(_children)     # graph edges, for topological sort
        self._op = _op                  # for debugging/visualization only

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, power):
        assert isinstance(power, (int, float)), "only int/float powers supported"
        out = Value(self.data ** power, (self,), f"**{power}")

        def _backward():
            self.grad += (power * self.data ** (power - 1)) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "ReLU")

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        # topological sort so every node's gradient is fully accumulated
        # (from ALL its consumers) before we push it further back
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)

        self.grad = 1.0  # dL/dL = 1, the seed of reverse-mode autodiff
        for node in reversed(topo):
            node._backward()

    # ---- convenience operators (all implemented in terms of the primitives above) ----
    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other if isinstance(other, Value) else -other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


if __name__ == "__main__":
    # Milestone 1 sanity check: f(x, y) = (x*y + x**2).tanh()
    # Manually differentiable, used as a hand-checkable smoke test.
    x = Value(2.0)
    y = Value(-3.0)
    z = (x * y + x ** 2).tanh()
    z.backward()
    print(f"z = {z.data:.6f}")
    print(f"dz/dx = {x.grad:.6f}")
    print(f"dz/dy = {y.grad:.6f}")
