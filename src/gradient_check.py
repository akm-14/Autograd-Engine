"""
Milestone 2: Numerical gradient checking.

This is the actual correctness proof for the whole engine -- the same
role the binomial tree played for the Longstaff-Schwartz project, or the
hand-computed trade sequences played for the order book engine. Central
finite differences approximate df/dx independently of the autograd
machinery entirely, so if the analytic (backward()) gradient and the
numerical gradient agree, that's strong evidence the chain-rule
implementation across every op is actually correct -- not just "runs
without crashing."

    df/dx ~= (f(x+h) - f(x-h)) / (2h)
"""
from src.scalar_engine import Value


def numerical_gradient(f, x0, h=1e-6):
    """f: plain python function taking/returning floats. x0: point to differentiate at."""
    return (f(x0 + h) - f(x0 - h)) / (2 * h)


def analytic_gradient(value_fn, x0):
    """value_fn: function taking a Value and returning a Value (builds the graph)."""
    x = Value(x0)
    out = value_fn(x)
    out.backward()
    return x.grad, out.data


def check(name, value_fn, plain_fn, x0, tol=1e-4):
    analytic_grad, out_val = analytic_gradient(value_fn, x0)
    numeric_grad = numerical_gradient(plain_fn, x0)
    diff = abs(analytic_grad - numeric_grad)
    ok = diff < tol
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<35} "
          f"analytic={analytic_grad:>10.6f}  numeric={numeric_grad:>10.6f}  diff={diff:.2e}")
    return ok


if __name__ == "__main__":
    import math

    results = []
    results.append(check("f(x) = x^2", lambda x: x ** 2, lambda x: x ** 2, x0=3.0))
    results.append(check("f(x) = x^3 - 2x", lambda x: x ** 3 - x * 2, lambda x: x ** 3 - 2 * x, x0=1.5))
    results.append(check("f(x) = tanh(x)", lambda x: x.tanh(), lambda x: math.tanh(x), x0=0.7))
    results.append(check("f(x) = relu(x - 1) * 3", lambda x: (x - 1).relu() * 3,
                          lambda x: max(0.0, x - 1) * 3, x0=2.3))
    results.append(check("f(x) = exp(x) / (1 + exp(x))  [sigmoid]",
                          lambda x: x.exp() / (Value(1.0) + x.exp()),
                          lambda x: math.exp(x) / (1 + math.exp(x)), x0=-0.5))
    results.append(check("f(x) = log(x^2 + 1)", lambda x: (x ** 2 + 1).log(),
                          lambda x: math.log(x ** 2 + 1), x0=2.0))
    results.append(check("f(x) = (x*x + 3*x).tanh() [chained, matches smoke test]",
                          lambda x: (x * x + x * 3).tanh(),
                          lambda x: math.tanh(x * x + 3 * x), x0=-1.2))

    print(f"\n{sum(results)}/{len(results)} gradient checks passed")
