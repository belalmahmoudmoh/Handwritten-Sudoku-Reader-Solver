"""Seeded generator: unique-solution Sudoku puzzles and handwritten-digit mosaics.

Mosaic rules (documented in docs/data_dictionary.md):
  * given cell  -> a real MNIST *test* image of that digit
  * blank cell  -> an all-zero 28x28 image (blank detection: mean pixel < 0.01)
  * clean cell  -> random test image of that digit that the NN reads correctly
  * injected hard cell -> random test image of that digit that the NN MISREADS
    (preferring images whose true digit is within the NN's top-3 guesses)
"""
import random
import numpy as np
from csp.sudoku_csp import solve

BLANK_THRESHOLD = 0.01


def random_full_grid(rng):
    r = solve([0] * 81, use_fc=True, use_ac3=False, order="mrv", rng=rng)
    return r.solution


def count_solutions(grid, limit=2):
    return solve(grid, use_fc=True, use_ac3=True, order="mrv", max_solutions=limit).solutions_found


def make_puzzle(rng, n_givens, attempts=40):
    """Return (puzzle, solution).  Removes cells while the solution stays unique."""
    sol = random_full_grid(rng)
    best = None
    for _ in range(attempts):
        puz = list(sol)
        cells = list(range(81))
        rng.shuffle(cells)
        n = 81
        for c in cells:
            if n <= n_givens:
                break
            keep = puz[c]
            puz[c] = 0
            if count_solutions(puz, 2) == 1:
                n -= 1
            else:
                puz[c] = keep
        if best is None or n < best[0]:
            best = (n, puz)
        if n <= n_givens:
            break
    if best[0] > n_givens:
        raise RuntimeError(f"could not reach {n_givens} givens (got {best[0]})")
    return best[1], sol


class Pools:
    """Test-image index pools per digit (1-9): easy = read correctly, hard = misread."""

    def __init__(self, model, X, y):
        P = model.predict_proba(X)
        pred = P.argmax(1)
        rank = (P > P[np.arange(len(y)), y][:, None]).sum(1)      # 0 = true digit is top-1
        self.easy, self.hard = {}, {}
        for d in range(1, 10):
            k = d - 1
            self.easy[d] = np.where((y == k) & (pred == k))[0]
            h = np.where((y == k) & (pred != k) & (rank <= 2))[0]       # true digit in top-3
            if len(h) == 0:
                h = np.where((y == k) & (pred != k))[0]
            if len(h) == 0:                                              # fallback: least confident
                idx = np.where(y == k)[0]
                h = idx[np.argsort(P[idx, k])[:10]]
            self.hard[d] = h
        self.X = X


def make_mosaic(puzzle, pools, rng, misreads=0):
    """Returns (cells[81,28,28], injected_cells list)."""
    givens = [c for c in range(81) if puzzle[c]]
    injected = sorted(rng.sample(givens, misreads)) if misreads else []
    cells = np.zeros((81, 28, 28), np.float32)
    for c in givens:
        d = puzzle[c]
        pool = pools.hard[d] if c in injected else pools.easy[d]
        cells[c] = pools.X[pool[rng.randrange(len(pool))]]
    return cells, injected


def stitch(cells):
    return cells.reshape(9, 9, 28, 28).transpose(0, 2, 1, 3).reshape(252, 252)


def is_blank(img):
    return float(img.mean()) < BLANK_THRESHOLD


def make_rng(*parts):
    return random.Random(hash_seed(parts))


def hash_seed(parts):
    s = 0
    for p in parts:
        s = (s * 1000003 + int(p) + 7) % (2 ** 31)
    return s
