# Autograd Engine — Reverse-Mode Automatic Differentiation From Scratch

All numbers below were run in this environment, not estimated. Reproduce
with `python3 -m tests.test_all` (8/8 passing) or `python3 -m src.train_digits`.

## Why this project, and what it actually proves

Anyone can call `.backward()` in PyTorch. Very few people who do that daily
can explain what actually happens when they do. This project builds the
mechanism itself: a computational graph is constructed as operations run,
each operation registers its own local gradient rule, and reverse-mode
automatic differentiation (the chain rule, applied automatically via a
topological sort of the graph) computes every gradient in one backward
pass. No autograd library is used anywhere in this codebase — numpy is
used only for array storage and elementwise/matrix math, never for
gradients.

**On the "too basic" feedback from an earlier IRIS classifier project:**
that project used a library's `.fit()` on 4 features / 3 trivially
separable classes. This project builds the thing `.fit()` and `.backward()`
are built on top of, and trains it on a meaningfully harder problem (64
features, 10 classes) with a numerically-verified correctness proof at
every layer — a different category of project, not a harder version of
the same one.

## Milestone 1 — Scalar autograd engine: DONE

A `Value` class wraps a float and builds a computational graph as
operations (`+`, `*`, `**`, `relu`, `tanh`, `exp`, `log`) are applied.
`.backward()` topologically sorts the graph and applies the chain rule
node-by-node, back to front.

Smoke test: `f(x,y) = tanh(x*y + x²)` at x=2, y=-3 → z=-0.964028,
dz/dx=0.070651, dz/dy=0.141302 (hand-verifiable via the chain rule).

`python3 -m src.scalar_engine`

## Milestone 2 — Numerical gradient checking: DONE (7/7 passed)

The actual correctness proof for the engine — central finite differences
(`(f(x+h) - f(x-h)) / 2h`) computed completely independently of the
autograd machinery, compared against the analytic `.backward()` result.
Tested across 7 functions of increasing complexity, from `x²` to a chained
`tanh(x·x + 3x)` expression matching the Milestone 1 smoke test:

| Function | Analytic grad | Numeric grad | Diff |
|---|---|---|---|
| x² | 6.000000 | 6.000000 | 8.4e-10 |
| x³ - 2x | 4.750000 | 4.750000 | 4.5e-10 |
| tanh(x) | 0.634740 | 0.634740 | 1.7e-11 |
| relu(x-1)·3 | 3.000000 | 3.000000 | 4.2e-10 |
| sigmoid (built from exp) | 0.235004 | 0.235004 | 3.9e-11 |
| log(x²+1) | 0.800000 | 0.800000 | 2.3e-11 |
| chained tanh expression | 0.031087 | 0.031087 | 2.3e-12 |

`python3 -m src.gradient_check`

## Milestone 3 — Tensor autograd engine: DONE

Same graph-construction idea as Milestone 1, re-implemented over numpy
arrays instead of individual floats — this is what makes training an
actual network computationally feasible (batched matrix ops instead of
one scalar at a time).

The genuinely hard part of this milestone, and worth being able to
explain: **gradient un-broadcasting.** When a bias vector of shape `(1, C)`
is added to a batch of shape `(N, C)`, numpy broadcasts it automatically
on the forward pass — but the backward pass has to correctly *sum* the
incoming `(N, C)` gradient back down to `(1, C)` for the bias, not just
reshape it. Getting this wrong is the single most common bug in a
from-scratch tensor autograd implementation. `Tensor._unbroadcast()`
handles this, and it's the one part of this project verified with its own
dedicated numerical gradient check (see Milestone 4 test table below) —
not left to "it trained, so it's probably fine."

## Milestone 4 — Layer library + optimizer: DONE

`Linear` (He-initialized weights), `ReLU`, `Sequential` container, plain
`SGD`, and a fused `softmax_cross_entropy` — implemented as one combined
op rather than composing separate `softmax()` and `log()` ops, both for
numerical stability (avoids computing `exp()` of large logits directly)
and because the combined gradient (`softmax_probs - one_hot_labels`) is
simpler and more standard to backprop through than chaining the two.

Full tensor-engine gradient check results (finite-difference verified,
`python3 -m tests.test_all`):

| Operation | Check |
|---|---|
| matmul | PASS |
| ReLU | PASS |
| softmax cross-entropy | PASS |
| broadcasted bias (the hard one, see above) | PASS |

## Milestone 5 — Trained on real (non-IRIS) data: DONE

Trained a 2-layer network (64 → 64 → 10, ReLU, softmax cross-entropy),
**built entirely from this project's own engine — no PyTorch, no sklearn
model** — on the sklearn `digits` dataset: 1,797 samples of 8×8 handwritten
digit images, 10 classes.

**Why `digits` and not MNIST, stated honestly:** this environment has no
network access to download MNIST. `digits` is the closest locally-available
equivalent — same problem type (handwritten digit image classification),
smaller scale (8×8 / ~1,800 samples vs. 28×28 / 60,000). Swapping in real
MNIST later requires changing only the data-loading function, nothing in
the engine or training loop.

| Epoch | Train loss | Train acc | Test acc |
|---|---|---|---|
| 0 | 1.4522 | 85.32% | 85.56% |
| 5 | 0.1849 | 97.01% | 95.56% |
| 20 | 0.0587 | 99.16% | 96.94% |
| 40 | 0.0276 | 99.86% | 97.50% |
| 59 (final) | 0.0167 | 99.93% | **97.22%** |

**Honest note on the last few epochs:** test accuracy peaks at 97.50%
around epoch 40 and drifts slightly down to 97.22% by epoch 59, while
train accuracy keeps climbing toward 99.93% — that gap is mild overfitting,
visible directly in the numbers rather than papered over. A held-out
validation set for early stopping, or L2 regularization, would be the
natural fix — noted in Future Work, not silently corrected by cherry-
picking the epoch-40 number instead of the final one.

`python3 -m src.train_digits`

---

## Design decisions to be ready to defend

- **No PyTorch/TensorFlow anywhere in this codebase**, including for
  validation — gradients are checked against finite differences, not
  against another autograd library. This is deliberate: checking against
  another framework's autograd only proves the two agree, not that either
  is right (though in practice finite differences and a mature framework
  agreeing is strong evidence). Finite-difference checking validates
  correctness from first principles instead.
- **Fused softmax + cross-entropy as one op**, not composed from separate
  ops. Direct chaining is more "textbook," but computing `exp()` of raw
  logits without the max-subtraction stability trick overflows easily,
  and the fused gradient is simpler. Worth being able to derive the fused
  gradient (`probs - one_hot`) on a whiteboard if asked.
- **`digits`, not MNIST** — stated above, a scope choice forced by this
  environment's lack of network access, not a hidden shortcut. Say so
  plainly if asked; don't imply this ran on real MNIST.
- **Plain SGD, no momentum/Adam.** Simpler optimizer, easier to reason
  about and defend fully; noted as a scope choice, not an oversight.

## Future work (not implemented, noted honestly)

- **Adam optimizer** — would train faster and likely reduce the mild
  overfitting seen in the final epochs by adapting per-parameter learning
  rates; single highest-value addition if there's time before an interview.
- **Convolutional layers** — the current network is fully-connected only;
  a `Conv2D` op (with its own, more involved backward pass) would let this
  scale to real MNIST/CIFAR-scale images properly rather than flattening
  pixels into a plain vector.
- **L2 regularization / dropout** — would directly address the train/test
  accuracy gap documented in Milestone 5.

---

## STAR-format resume bullets

**Option A — single bullet:**
> Built a reverse-mode automatic differentiation engine from scratch in
> Python (no PyTorch/TensorFlow), implementing scalar and tensor-level
> computational graphs, verified against finite-difference gradient
> checks (7/7 scalar, 4/4 tensor ops including broadcasted-gradient
> correctness); trained a from-scratch 2-layer network to 97.2% test
> accuracy on a 10-class handwritten digit dataset.

**Option B — split into 2 bullets:**
> - Implemented a reverse-mode autodiff engine (scalar and batched-tensor
>   versions) from first principles, with each operation registering its
>   own local gradient rule and a topological-sort-based backward pass;
>   verified all gradients against independent finite-difference checks.
> - Built a small neural network layer library (Linear, ReLU, fused
>   softmax cross-entropy, SGD) on top of the engine and trained a 2-layer
>   network to 97.2% test accuracy on a 10-class digit classification task,
>   using no external ML framework.

**What NOT to write:**
- "Built a deep learning framework" — this is a small, from-scratch
  autograd + 2-layer-network demo, not a framework with the scope of even
  a minimal production library. "Autograd engine" is the accurate,
  defensible term.
- "Trained on MNIST" — it wasn't; it was trained on sklearn `digits`. Say
  so if asked; the honest answer is more credible than the inflated one.
- Don't claim gradients were validated "against PyTorch" — they weren't;
  they were validated against finite differences, which is arguably the
  more fundamental check. Don't overstate a comparison that didn't happen.

---

## Repo structure

```
autograd-engine/
├── src/
│   ├── scalar_engine.py    # Milestone 1
│   ├── gradient_check.py   # Milestone 2
│   ├── tensor_engine.py    # Milestone 3
│   ├── nn.py                # Milestone 4 (Linear, ReLU, Sequential, SGD)
│   └── train_digits.py     # Milestone 5
├── tests/
│   └── test_all.py          # 8 correctness checks, dependency-free
├── results/
│   └── training_output.txt # saved output of the training run above
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
python3 -m tests.test_all       # correctness checks (8/8)
python3 -m src.train_digits     # full training run
```
