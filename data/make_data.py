"""Download (if needed) and preprocess MNIST for the Sudoku digit reader.

    python -m data.make_data            # seed 0

Steps (all deterministic, fixed seed):
  1. get the 4 gzip IDX files into data/raw/ (mirror list below; keep local copy)
  2. split 10,000 images off the 60,000 training images as validation (seeded)
  3. drop digit 0 everywhere (Sudoku uses 1-9); labels become 0..8 (= digit-1)
  4. scale pixels to [0,1], store float32 in data/processed/mnist19.npz
The official 10,000-image test set is never used for training or tuning.
"""
import gzip, hashlib, json, os, sys, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed", "mnist19.npz")
FILES = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
         "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
MIRRORS = ["https://raw.githubusercontent.com/fgnt/mnist/master/",
           "https://ossci-datasets.s3.amazonaws.com/mnist/",
           "https://yann.lecun.com/exdb/mnist/"]


def fetch(name):
    path = os.path.join(RAW, name + ".gz")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    os.makedirs(RAW, exist_ok=True)
    for m in MIRRORS:
        try:
            print("downloading", m + name + ".gz")
            urllib.request.urlretrieve(m + name + ".gz", path)
            if os.path.getsize(path) > 1000:
                return path
        except Exception as e:  # try next mirror
            print("  failed:", e)
    sys.exit(f"could not download {name}; place the .gz files in {RAW}")


def read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def main(seed=0):
    Xtr, ytr, Xte, yte = (read_idx(fetch(f)) for f in FILES)
    assert Xtr.shape == (60000, 28, 28) and Xte.shape == (10000, 28, 28)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(60000)
    val_idx, tr_idx = perm[:10000], perm[10000:]

    def prep(X, y, idx=None):
        if idx is not None:
            X, y = X[idx], y[idx]
        keep = y != 0                                   # drop digit 0
        return (X[keep].astype(np.float32) / 255.0), (y[keep].astype(np.int64) - 1)

    Xt, yt = prep(Xtr, ytr, tr_idx)
    Xv, yv = prep(Xtr, ytr, val_idx)
    Xs, ys = prep(Xte, yte)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, X_train=Xt, y_train=yt, X_val=Xv, y_val=yv, X_test=Xs, y_test=ys)
    info = {"seed": seed, "train": len(yt), "val": len(yv), "test": len(ys),
            "sha256_raw": {f: hashlib.sha256(open(fetch(f), "rb").read()).hexdigest()[:16] for f in FILES}}
    json.dump(info, open(os.path.join(ROOT, "data", "processed", "manifest.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
