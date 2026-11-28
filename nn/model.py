"""Small MLP (784-256-128-9) in pure NumPy with Adam, plus temperature scaling.
Labels are 0..8 (digit-1)."""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes=(784, 256, 128, 9), seed=0):
        rng = np.random.RandomState(seed)
        self.sizes = sizes
        self.W = [rng.randn(a, b).astype(np.float32) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.T = 1.0                                   # temperature (set by calibration)

    def logits(self, X):
        h = X.reshape(len(X), -1)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.maximum(h @ W + b, 0)
        return h @ self.W[-1] + self.b[-1]

    def predict_proba(self, X, calibrated=True):
        out = []
        for i in range(0, len(X), 4096):
            out.append(softmax(self.logits(X[i:i + 4096]) / (self.T if calibrated else 1.0)))
        return np.concatenate(out)

    def fit(self, Xtr, ytr, Xv, yv, epochs=15, lr=1e-3, batch=128, l2=1e-5, seed=0, verbose=True):
        rng = np.random.RandomState(seed)
        Xtr = Xtr.reshape(len(Xtr), -1)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t, best, best_state = 0, 1e9, None
        L = len(self.W)
        for ep in range(epochs):
            perm = rng.permutation(len(Xtr))
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                x, y = Xtr[idx], ytr[idx]
                acts = [x]
                h = x
                for W, b in zip(self.W[:-1], self.b[:-1]):
                    h = np.maximum(h @ W + b, 0)
                    acts.append(h)
                p = softmax(h @ self.W[-1] + self.b[-1])
                d = p
                d[np.arange(len(y)), y] -= 1
                d /= len(y)
                gW, gb = [None] * L, [None] * L
                for l in range(L - 1, -1, -1):
                    gW[l] = acts[l].T @ d + l2 * self.W[l]
                    gb[l] = d.sum(0)
                    if l:
                        d = (d @ self.W[l].T) * (acts[l] > 0)
                grads = gW + gb
                t += 1
                for k, (p_, g) in enumerate(zip(params, grads)):
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    p_ -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            pv = self.predict_proba(Xv, calibrated=False)
            vl = nll(pv, yv)
            va = (pv.argmax(1) == yv).mean()
            if verbose:
                print(f"epoch {ep + 1:2d}  val NLL {vl:.4f}  val acc {va:.4f}")
            if vl < best:
                best, best_state = vl, ([w.copy() for w in self.W], [b.copy() for b in self.b])
        self.W, self.b = best_state

    def calibrate(self, Xv, yv):
        z = self.logits(Xv)
        grid = np.linspace(0.3, 4.0, 371)
        self.T = float(grid[np.argmin([nll(softmax(z / T), yv) for T in grid])])
        return self.T

    def save(self, path):
        np.savez(path, T=self.T, sizes=np.array(self.sizes),
                 **{f"W{i}": w for i, w in enumerate(self.W)}, **{f"b{i}": b for i, b in enumerate(self.b)})

    @staticmethod
    def load(path):
        d = np.load(path)
        net = MLP(tuple(int(s) for s in d["sizes"]))
        net.W = [d[f"W{i}"] for i in range(len(net.W))]
        net.b = [d[f"b{i}"] for i in range(len(net.b))]
        net.T = float(d["T"])
        return net


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def confusion(pred, y, k=9):
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, pred), 1)
    return cm
