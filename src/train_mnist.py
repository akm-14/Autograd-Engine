import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.tensor_engine import Tensor
from src.nn import Linear, ReLU, Sequential, SGD


def load_data(seed=42):
    train = np.loadtxt("data/mnist_train.csv", delimiter=",")
    test = np.loadtxt("data/mnist_test.csv", delimiter=",")

    y_train, X_train = train[:, 0].astype(np.int64), train[:, 1:].astype(np.float64)
    y_test, X_test = test[:, 0].astype(np.int64), test[:, 1:].astype(np.float64)

    mean, std = X_train.mean(), X_train.std()
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std  # use train's mean/std, not test's — avoids leakage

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
    print("Training a 2-layer network (own autograd engine only) on MNIST")
    print("(784 features, 10 classes, ~60000 samples -- real MNIST)\n")
    model, history, (X_test, y_test) = train()

    final_test_acc = accuracy(model, X_test, y_test)
    print(f"\nFinal test accuracy: {final_test_acc:.4f}")
