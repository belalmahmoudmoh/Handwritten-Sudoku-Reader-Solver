import random, pytest
from csp.sudoku_csp import solve, ac3, grid_to_domains, is_valid_solution, duplicate_pairs

CLASSIC = [int(x) for x in "530070000600195000098000060800060003400803001700020006060000280000419005000080079"]
CONFIGS = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("fc,ac", CONFIGS)
def test_normal_solves_classic_puzzle_in_every_config(fc, ac):
    r = solve(CLASSIC, use_fc=fc, use_ac3=ac)
    assert r.status == "solved" and is_valid_solution(r.solution, CLASSIC)


def test_normal_all_configs_same_unique_solution():
    sols = {tuple(solve(CLASSIC, use_fc=f, use_ac3=a).solution) for f, a in CONFIGS}
    assert len(sols) == 1


def test_normal_fc_and_ac3_reduce_work_with_counters():
    bt = solve(CLASSIC, False, False).stats
    fc = solve(CLASSIC, True, False).stats
    both = solve(CLASSIC, True, True).stats
    assert bt.assignments > fc.assignments > both.assignments
    assert bt.prunings == 0 and fc.prunings > 0 and both.ac3_removed > 0
    assert bt.backtracks > 0


def test_normal_mrv_order_solves():
    r = solve(CLASSIC, True, True, order="mrv")
    assert r.status == "solved" and r.stats.assignments <= solve(CLASSIC, True, True).stats.assignments


def test_normal_uniqueness_count():
    assert solve(CLASSIC, True, True, max_solutions=2).solutions_found == 1


def test_edge_empty_grid_is_solvable():
    r = solve([0] * 81, True, True, order="mrv", rng=random.Random(1))
    assert r.status == "solved" and is_valid_solution(r.solution)


def test_edge_complete_grid_needs_no_search():
    full = solve(CLASSIC).solution
    r = solve(full, True, True)
    assert r.status == "solved" and r.stats.assignments == 0 and r.solution == full


def test_edge_single_blank_cell():
    full = solve(CLASSIC).solution
    g = list(full); g[40] = 0
    assert solve(g, False, False).solution == full


def test_edge_node_limit_is_reported_not_silent():
    r = solve([0] * 81, False, False, node_limit=5)
    assert r.status == "limit" and "limit" in r.reason


def test_impossible_two_equal_givens_in_row_ac3_message():
    g = list(CLASSIC); g[1] = 5                       # 5 already at r1c1
    r = solve(g, True, True)
    assert r.status == "no_solution" and "AC-3" in r.reason
    for fc, ac in [(False, False), (True, False)]:
        assert solve(g, fc, ac).status == "no_solution"


def test_impossible_cell_with_no_candidate():
    g = [0] * 81
    g[0:8] = [1, 2, 3, 4, 5, 6, 7, 8]                 # row 1 needs a 9 at r1c9 ...
    g[8 + 9] = 9                                       # ... but r2c9 holds 9 (same column)
    r = solve(g, True, True)
    assert r.status == "no_solution" and r.reason
    assert solve(g, False, False, order="mrv").status == "no_solution"
