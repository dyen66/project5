# CSC 242: Intro to AI - Project 5: Neural Networks
# Author: David Yen
# Date: April 29, 2026

import sys
import numpy as np


def load_data(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append([float(v) for v in line.split()])
    data = np.array(rows, dtype=np.float64)
    return data[:, :-1], data[:, -1]


def compute_standardizer(X):
    mu    = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0  
    return mu, sigma


def apply_standardizer(X, mu, sigma):
    return (X - mu) / sigma



def compute_f1(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def binary_cross_entropy(y_true, y_prob, eps=1e-12):
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))



class MLP:

    def __init__(self, input_dim, hidden_units, seed=42):
        rng = np.random.default_rng(seed)
        std = 0.1
        self.W1 = rng.normal(0.0, std, (hidden_units, input_dim))
        self.b1 = np.zeros(hidden_units)
        self.W2 = rng.normal(0.0, std, hidden_units)
        self.b2 = np.zeros(1)

        self._cache = None  


    def forward(self, X):
        Z1    = X @ self.W1.T + self.b1         
        A1    = np.tanh(Z1)                       
        Z2    = A1 @ self.W2 + self.b2            
        Y_hat = 1.0 / (1.0 + np.exp(-Z2))        
        self._cache = (X, Z1, A1, Z2, Y_hat)
        return Y_hat


    def backward(self, y_true):
        X, Z1, A1, Z2, Y_hat = self._cache
        N = float(X.shape[0])

        dZ2 = (Y_hat - y_true) / N               
        dW2 = A1.T @ dZ2                          
        db2 = np.sum(dZ2)                         

        dA1 = np.outer(dZ2, self.W2)              
        dZ1 = dA1 * (1.0 - A1 ** 2)              
        dW1 = dZ1.T @ X                           
        db1 = dZ1.sum(axis=0)                     

        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": np.array([db2])}


    def _sgd_step(self, grads, lr):
        self.W1 -= lr * grads["dW1"]
        self.b1 -= lr * grads["db1"]
        self.W2 -= lr * grads["dW2"]
        self.b2 -= lr * grads["db2"]


    def predict_proba(self, X):
        return self.forward(X)


    def fit(self, X_train, y_train, epochs, lr,
            batch_size=128,
            X_dev=None, y_dev=None,
            verbose=True):

        N = X_train.shape[0]
        history = {"train_loss": [], "train_f1": [], "dev_f1": []}

        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(N)
            Xs, ys = X_train[perm], y_train[perm]

            for start in range(0, N, batch_size):
                Xb = Xs[start : start + batch_size]
                yb = ys[start : start + batch_size]
                self.forward(Xb)
                grads = self.backward(yb)
                self._sgd_step(grads, lr)

            y_hat_tr = self.predict_proba(X_train)
            loss  = binary_cross_entropy(y_train, y_hat_tr)
            f1_tr = compute_f1(y_train, y_hat_tr)
            history["train_loss"].append(loss)
            history["train_f1"].append(f1_tr)

            dev_str = ""
            if X_dev is not None and y_dev is not None:
                y_hat_dev = self.predict_proba(X_dev)
                f1_dev    = compute_f1(y_dev, y_hat_dev)
                history["dev_f1"].append(f1_dev)
                dev_str = f"  dev_f1={f1_dev:.4f}"

            if verbose:
                print(f"Epoch {epoch:4d}  loss={loss:.4f}  "
                      f"train_f1={f1_tr:.4f}{dev_str}")

        return history



def main():
    if len(sys.argv) != 5:
        print("Usage: python3 main.py <dataset> <hidden_units> <epochs> <learning_rate>")
        sys.exit(1)

    dataset_path  = sys.argv[1]
    hidden_units  = int(sys.argv[2])
    epochs        = int(sys.argv[3])
    learning_rate = float(sys.argv[4])

    print(f"Loading {dataset_path} ...")
    X, y = load_data(dataset_path)
    mu, sigma = compute_standardizer(X)
    X = apply_standardizer(X, mu, sigma)

    n_features = X.shape[1]
    print(f"  Samples={len(y)}  Features={n_features}  "
          f"Hidden={hidden_units}  Epochs={epochs}  LR={learning_rate}")

    model = MLP(input_dim=n_features, hidden_units=hidden_units, seed=42)
    model.fit(X, y, epochs=epochs, lr=learning_rate, batch_size=128, verbose=True)

    y_hat = model.predict_proba(X)
    print(f"\nFinal F1 on {dataset_path}: {compute_f1(y, y_hat):.4f}")


if __name__ == "__main__":
    main()