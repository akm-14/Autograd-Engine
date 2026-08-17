"""
Full correctness suite. Run with: python3 -m tests.test_all
"""
import sys
import numpy as np
sys.path.insert(0, ".")

from src.scalar_engine import Value
from src.gradient_check import numerical_gradient, analytic_gradient
from src.tensor_engine import Tensor
from src.nn import Linear, ReLU, Sequential, SGD
from src.train_digits import load_data, accuracy, train

PASS, FAIL = [], []


def check(name, condition):
    (PASS if condition else FAIL).append(name)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")


def numerical_tensor_gradient(f, x, h=1e-5):
    """Finite-difference gradient check for a tensor function, elementwise."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + h
        plus = f(x)
        x[idx] = orig - h
        minus = f(x)
        x[idx] = orig
        grad[idx] = (plus - minus) / (2 * h)
    return grad


def run():
    # --- Scalar engine gradient checks (already proven in gradient_check.py, re-asserted here) ---
    import math
    ag, _ = analytic_gradient(lambda x: x ** 2, 3.0)
    ng = numerical_gradient(lambda x: x ** 2, 3.0)
    check("Scalar engine: d/dx(x^2) matches numerical gradient", abs(ag - ng) < 1e-4)

    ag, _ = analytic_gradient(lambda x: x.tanh(), 0.5)
    ng = numerical_gradient(lambda x: math.tanh(x), 0.5)
    check("Scalar engine: d/dx(tanh(x)) matches numerical gradient", abs(ag - ng) < 1e-4)

    # --- Tensor engine: matmul + add gradient check ---
    rng = np.random.default_rng(0)
    W_data = rng.standard_normal((4, 3))
    x_data = rng.standard_normal((2, 4))

    def loss_fn(W_flat_shape_check):
        pass  # placeholder, real check below uses closures directly

    W = Tensor(W_data.copy())
    x = Tensor(x_data.copy())
    out = x.matmul(W)
    loss = out.sum()
    loss.backward()
    analytic_grad_W = W.grad.copy()

    def f_scalar(W_arr):
        return (x_data @ W_arr).sum()

    numeric_grad_W = numerical_tensor_gradient(f_scalar, W_data.copy())
    check("Tensor engine: matmul gradient matches numerical gradient",
          np.allclose(analytic_grad_W, numeric_grad_W, atol=1e-4))

    # --- Tensor engine: ReLU gradient check ---
    x2_data = rng.standard_normal((5,))
    x2 = Tensor(x2_data.copy())
    out2 = x2.relu().sum()
    out2.backward()
    analytic_grad_relu = x2.grad.copy()
    numeric_grad_relu = numerical_tensor_gradient(lambda a: np.maximum(0, a).sum(), x2_data.copy())
    check("Tensor engine: ReLU gradient matches numerical gradient",
          np.allclose(analytic_grad_relu, numeric_grad_relu, atol=1e-4))

    # --- Softmax cross-entropy gradient check ---
    logits_data = rng.standard_normal((3, 4))
    labels = np.array([1, 0, 3])

    logits = Tensor(logits_data.copy())
    loss_t, _ = logits.softmax_cross_entropy(labels)
    loss_t.backward()
    analytic_grad_logits = logits.grad.copy()

    def xent_scalar(logits_arr):
        shifted = logits_arr - logits_arr.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        n = logits_arr.shape[0]
        return -np.log(probs[np.arange(n), labels] + 1e-12).mean()

    numeric_grad_logits = numerical_tensor_gradient(xent_scalar, logits_data.copy())
    check("Tensor engine: softmax cross-entropy gradient matches numerical gradient",
          np.allclose(analytic_grad_logits, numeric_grad_logits, atol=1e-4))

    # --- Bias broadcasting gradient check (the trickiest part of tensor autograd) ---
    b_data = rng.standard_normal((1, 3))
    b = Tensor(b_data.copy())
    x3 = Tensor(rng.standard_normal((5, 3)))
    out3 = (x3 + b).sum()
    out3.backward()
    analytic_grad_b = b.grad.copy()

    x3_fixed = x3.data.copy()

    def bias_scalar(b_arr):
        return (x3_fixed + b_arr).sum()

    numeric_grad_b = numerical_tensor_gradient(bias_scalar, b_data.copy())
    check("Tensor engine: broadcasted bias gradient matches numerical gradient "
          "(sums correctly across the batch dim)",
          np.allclose(analytic_grad_b, numeric_grad_b, atol=1e-4))

    # --- End-to-end training sanity: does it actually learn, on real (non-IRIS) data? ---
    model, history, (X_test, y_test) = train(epochs=20, seed=1)
    final_acc = accuracy(model, X_test, y_test)
    check("End-to-end: trained network beats random-guess baseline (10%) by a wide margin",
          final_acc > 0.85)
    check("End-to-end: trained network achieves >90% test accuracy on digits (non-trivial, non-IRIS)",
          final_acc > 0.90)

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    run()
