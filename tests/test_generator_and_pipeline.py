import os, random
import numpy as np
import pytest
from data.puzzles import make_puzzle, count_solutions, Pools, make_mosaic, stitch, is_blank
from csp.sudoku_csp import is_valid_solution

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_MODEL = os.path.exists(os.path.join(ROOT, "nn", "weights.npz")) and \
    os.path.exists(os.path.join(ROOT, "data", "processed", "mnist19.npz"))
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="run make_data and nn.train first")


def test_normal_generator_unique_and_valid():
    puz, sol = make_puzzle(random.Random(2), 30)
    assert sum(1 for v in puz if v) == 30 and is_valid_solution(sol, puz) and count_solutions(puz) == 1


def test_normal_generator_is_seeded():
    assert make_puzzle(random.Random(9), 32) == make_puzzle(random.Random(9), 32)
    assert make_puzzle(random.Random(9), 32) != make_puzzle(random.Random(10), 32)


def test_edge_generator_hard_target_25_givens():
    puz, _ = make_puzzle(random.Random(4), 25)
    assert sum(1 for v in puz if v) == 25 and count_solutions(puz) == 1


def test_edge_blank_rule():
    assert is_blank(np.zeros((28, 28), np.float32)) and not is_blank(np.full((28, 28), 0.2, np.float32))


@needs_model
def test_normal_pipeline_recovers_exact_solution_with_one_misread():
    from nn.model import MLP
    from integration.pipeline import solve_mosaic
    d = np.load(os.path.join(ROOT, "data", "processed", "mnist19.npz"))
    net = MLP.load(os.path.join(ROOT, "nn", "weights.npz"))
    pools = Pools(net, d["X_test"], d["y_test"])
    ok = 0
    for seed in range(8):
        rng = random.Random(seed)
        puz, sol = make_puzzle(rng, 32)
        cells, inj = make_mosaic(puz, pools, rng, 1)
        out = solve_mosaic(net, cells, goal="unique")
        ok += out.solved and out.search.solution == sol
    assert ok >= 6                                   # NN-guided correction usually succeeds


@needs_model
def test_normal_mosaic_shape_and_clean_reading():
    from nn.model import MLP
    from integration.reader import read_mosaic
    d = np.load(os.path.join(ROOT, "data", "processed", "mnist19.npz"))
    net = MLP.load(os.path.join(ROOT, "nn", "weights.npz"))
    pools = Pools(net, d["X_test"], d["y_test"])
    rng = random.Random(1)
    puz, _ = make_puzzle(rng, 30)
    cells, _ = make_mosaic(puz, pools, rng, 0)
    assert stitch(cells).shape == (252, 252)
    grid, _ = read_mosaic(net, cells)
    assert grid == puz                               # clean cells are read correctly by construction


@needs_model
def test_impossible_pipeline_reports_unreadable_message():
    from nn.model import MLP
    from integration.pipeline import solve_mosaic
    d = np.load(os.path.join(ROOT, "data", "processed", "mnist19.npz"))
    net = MLP.load(os.path.join(ROOT, "nn", "weights.npz"))
    pools = Pools(net, d["X_test"], d["y_test"])
    rng = random.Random(3)
    puz, _ = make_puzzle(rng, 30)
    cells, _ = make_mosaic(puz, pools, rng, 4)
    out = solve_mosaic(net, cells, max_corrections=1, max_expansions=400)
    assert not out.solved and out.message.startswith("UNREADABLE")
