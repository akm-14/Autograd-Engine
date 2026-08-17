"""
Milestone 5: Train a network built entirely from this project's own
autograd engine (no PyTorch, no sklearn model) on the sklearn `digits`
dataset -- explicitly NOT iris, and here's why that choice matters:

Iris is 4 features, 3 classes, linearly separable -- nearly any classifier
gets ~95%+ with almost no effort, which is exactly why "IRIS classifier"
reads as too basic on a resume. `digits` is 64 features (8x8 pixel images
of handwritten digits), 10 classes, ~1800 samples -- meaningfully harder,
requires an actual multi-layer network to do well, and is a genuine
(if small-scale) computer vision problem: classifying handwritten digit
images. This project doesn't use MNIST itself only because this sandboxed
environment doesn't have network access to download it; `digits` is the
honest, locally-available substitute with the same qualitative shape
(handwritten digit image classification), just smaller (8x8 vs 28x28,
~1800 vs 60,000 samples). Swapping in real MNIST later requires no code
changes beyond the data-loading step.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src.tensor_engine import Tensor
from src.nn import Linear, ReLU, Sequential, SGD


def load_data(seed=42):
    data = load_digits()
    X, y = data.data, data.target
    X = (X - X.mean()) / X.std()  # normalize -- matters a lot for training stability
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    return X_train, X_test, y_train, y_test


def accuracy(model, X, y):
    logits = model(Tensor(X))
    preds = logits.data.argmax(axis=1)
    return (preds == y).mean()


def train(epochs=60, lr=0.05, batch_size=32, hidden=64, seed=42):
    X_train, X_test, y_train, y_test = load_data(seed)
    n_features, n_classes = X_train.shape[1], 10

    model = Sequential(
        Linear(n_features, hidden, seed=seed),
        ReLU(),
        Linear(hidden, n_classes, seed=seed + 1),
    )
    opt = SGD(model.parameters(), lr=lr)

    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    history = []

    for epoch in range(epochs):
        perm = rng.permutation(n)
        X_shuf, y_shuf = X_train[perm], y_train[perm]
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            xb = X_shuf[start:start + batch_size]
            yb = y_shuf[start:start + batch_size]

            opt.zero_grad()
            logits = model(Tensor(xb))
            loss, _ = logits.softmax_cross_entropy(yb)
            loss.backward()
            opt.step()

            epoch_loss += loss.data
            n_batches += 1

        if epoch % 5 == 0 or epoch == epochs - 1:
            train_acc = accuracy(model, X_train, y_train)
            test_acc = accuracy(model, X_test, y_test)
            history.append((epoch, epoch_loss / n_batches, train_acc, test_acc))
            print(f"epoch {epoch:>3} | loss {epoch_loss/n_batches:.4f} "
                  f"| train_acc {train_acc:.4f} | test_acc {test_acc:.4f}")

    return model, history, (X_test, y_test)


if __name__ == "__main__":
    print("Training a 2-layer network (own autograd engine only) on sklearn digits")
    print("(64 features, 10 classes, ~1800 samples -- not IRIS)\n")
    model, history, (X_test, y_test) = train()

    final_test_acc = accuracy(model, X_test, y_test)
    print(f"\nFinal test accuracy: {final_test_acc:.4f}")
