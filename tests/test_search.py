import itertools, math, random
import numpy as np
import pytest
from csp.sudoku_csp import solve, cell_name
from search.correction_search import correct_and_solve, random_correct_and_solve
from data.puzzles import make_puzzle

CLASSIC = [int(x) for x in "530070000600195000098000060800060003400803001700020006060000280000419005000080079"]


def synthetic(grid, wrong, truth, p_read=0.5, p_true=0.4):
    """Probability matrix: confident everywhere except `wrong` cells, where the true digit is runner-up."""
    P = np.zeros((81, 9))
    for c, v in enumerate(grid):
        if v:
            P[c] = 0.1 / 8
            P[c, v - 1] = 0.9
    for c in wrong:
        P[c] = 0.1 / 7
        P[c, grid[c] - 1] = p_read
        P[c, truth[c] - 1] = p_true
    return P


def misread(grid_true, cell, new):
    g = list(grid_true); g[cell] = new
    return g


def test_normal_known_answer_single_misread():
    # r1c1 is 5 in the classic puzzle; read it as 3 (conflicts with r1c3? no: 3 sits at r1c2 -> duplicate)
    g = misread(CLASSIC, 0, 3)
    P = synthetic(g, [0], CLASSIC)
    exp_cost = math.log(0.5) - math.log(0.4)
    for algo in ("ucs", "greedy", "astar"):
        r = correct_and_solve(g, P, algo=algo)
        assert r.status == "solved"
        assert [(c.cell, c.read, c.new) for c in r.corrections] == [(0, 3, 5)]
        assert r.total_cost == pytest.approx(exp_cost)
        assert r.stats.expanded >= 1 and r.stats.generated >= 1 and r.stats.goal_tests >= 2


def test_normal_no_misread_needs_no_correction():
    P = synthetic(CLASSIC, [], CLASSIC)
    r = correct_and_solve(CLASSIC, P)
    assert r.status == "solved" and r.corrections == [] and r.stats.expanded == 0


def test_normal_ucs_matches_brute_force_on_small_problem():
    rng = random.Random(5)
    puz, truth = make_puzzle(rng, 30)
    cells = [c for c in range(81) if puz[c]]
    bad = rng.sample(cells, 2)
    g = list(puz)
    for c in bad:
        g[c] = rng.choice([d for d in range(1, 10) if d != puz[c]])
    P = synthetic(g, bad, puz)
    r = correct_and_solve(g, P, algo="ucs", n_alt=1, max_corrections=2)
    # brute force: every set of <=2 single-alternative corrections
    alt = {}
    for c in cells:
        order = np.argsort(-P[c])
        alt[c] = (int(order[1]) + 1, math.log(P[c, order[0]]) - math.log(P[c, order[1]]))
    best = math.inf
    for k in range(0, 3):
        for combo in itertools.combinations(cells, k):
            gg = list(g)
            for c in combo:
                gg[c] = alt[c][0]
            if solve(gg, True, True, order="mrv").solutions_found:
                best = min(best, sum(alt[c][1] for c in combo))
    assert r.status == "solved" and r.total_cost == pytest.approx(best)


def test_normal_astar_cost_equals_ucs_cost_and_expands_no_more():
    rng = random.Random(11)
    puz, truth = make_puzzle(rng, 30)
    cells = [c for c in range(81) if puz[c]]
    bad = rng.sample(cells, 2)
    g = list(puz)
    for c in bad:
        g[c] = rng.choice([d for d in range(1, 10) if d != puz[c]])
    P = synthetic(g, bad, puz)
    u = correct_and_solve(g, P, algo="ucs")
    a = correct_and_solve(g, P, algo="astar")
    assert a.total_cost == pytest.approx(u.total_cost) and a.stats.expanded <= u.stats.expanded


def test_normal_random_baseline_runs_and_counts():
    g = misread(CLASSIC, 0, 3)
    r = random_correct_and_solve(g, random.Random(0), budget=300, max_corrections=1)
    assert r.stats.goal_tests >= 2


def test_edge_max_corrections_zero_never_corrects():
    g = misread(CLASSIC, 0, 3)
    r = correct_and_solve(g, synthetic(g, [0], CLASSIC), max_corrections=0)
    assert r.status == "unreadable" and r.corrections == []


def test_edge_uniqueness_goal_rejects_multi_solution_puzzle():
    g = list(solve(CLASSIC).solution)
    for c in range(0, 81, 2):          # remove many cells -> many solutions
        g[c] = 0
    P = synthetic([v or 1 for v in g], [], CLASSIC)
    r = correct_and_solve(g, P, goal="unique", max_corrections=0)
    assert r.status == "unreadable"
    assert correct_and_solve(g, P, goal="solvable", max_corrections=0).status == "solved"


def test_edge_expansion_limit_is_reported():
    g = list(CLASSIC)
    g[1] = 5; g[2] = 5; g[3] = 5                       # three hard conflicts
    r = correct_and_solve(g, synthetic(g, [], CLASSIC), max_corrections=3, max_expansions=5)
    assert r.status == "unreadable" and "expansion limit" in r.message


def test_impossible_needs_more_corrections_than_allowed():
    g = misread(misread(CLASSIC, 0, 3), 80, 1)         # two independent misreads, allowed: 1
    P = synthetic(g, [0, 80], CLASSIC)
    r = correct_and_solve(g, P, max_corrections=1)
    assert r.status == "unreadable"
    assert r.message.startswith("UNREADABLE") and "Least confident cells" in r.message
    assert len(r.least_confident) == 5 and r.solution is None


def test_impossible_every_cell_certain_but_puzzle_contradictory():
    g = list(CLASSIC); g[1] = 5
    r = correct_and_solve(g, synthetic(g, [], CLASSIC), max_corrections=0)
    assert r.status == "unreadable" and "UNREADABLE" in r.message
