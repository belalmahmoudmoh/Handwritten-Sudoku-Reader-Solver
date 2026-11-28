"""Train the digit classifier, calibrate it, compare with logistic regression.
    python -m nn.train
Writes nn/weights.npz, results/nn_results.json and results/nn_*.png"""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from nn.model import MLP, nll, ece, confusion

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data():
    return np.load(os.path.join(ROOT, "data", "processed", "mnist19.npz"))


def metrics(p, y):
    return {"accuracy": float((p.argmax(1) == y).mean()), "nll": nll(p, y), "ece": ece(p, y)}


def main(seed=0, epochs=15):
    d = load_data()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    net = MLP(seed=seed)
    t0 = time.time()
    net.fit(d["X_train"], d["y_train"], d["X_val"], d["y_val"], epochs=epochs, seed=seed)
    T = net.calibrate(d["X_val"], d["y_val"])
    print(f"trained in {time.time() - t0:.0f}s, temperature T={T:.3f}")
    net.save(os.path.join(ROOT, "nn", "weights.npz"))

    yt = d["y_test"]
    p_raw = net.predict_proba(d["X_test"], calibrated=False)
    p_cal = net.predict_proba(d["X_test"], calibrated=True)
    t0 = time.time()
    lr = LogisticRegression(max_iter=200)
    lr.fit(d["X_train"].reshape(len(d["X_train"]), -1), d["y_train"])
    p_lr = lr.predict_proba(d["X_test"].reshape(len(yt), -1))
    print(f"logistic regression fitted in {time.time() - t0:.0f}s")
    res = {"temperature": T, "mlp_raw": metrics(p_raw, yt), "mlp_temp_scaled": metrics(p_cal, yt),
           "logreg": metrics(p_lr, yt), "n_test": int(len(yt)),
           "confusion_matrix_mlp": confusion(p_cal.argmax(1), yt).tolist()}
    json.dump(res, open(os.path.join(ROOT, "results", "nn_results.json"), "w"), indent=1)
    for k in ("mlp_raw", "mlp_temp_scaled", "logreg"):
        print(k, {a: round(b, 4) for a, b in res[k].items()})

    # confusion matrix
    cm = np.array(res["confusion_matrix_mlp"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(9):
        for j in range(9):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(9)); ax.set_xticklabels(range(1, 10)); ax.set_yticks(range(9)); ax.set_yticklabels(range(1, 10))
    ax.set_xlabel("predicted digit"); ax.set_ylabel("true digit"); ax.set_title("MLP confusion matrix (test)")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "nn_confusion.png"), dpi=130); plt.close(fig)

    # reliability diagram
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for name, p in (("MLP raw", p_raw), ("MLP temp-scaled", p_cal), ("LogReg", p_lr)):
        conf, ok = p.max(1), (p.argmax(1) == yt)
        edges = np.linspace(0.1, 1, 10)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (conf > lo) & (conf <= hi)
            if s.sum() >= 10:
                xs.append(conf[s].mean()); ys.append(ok[s].mean())
        ax.plot(xs, ys, "o-", label=name)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend(); ax.set_title("Reliability diagram (test)")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "nn_calibration.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
