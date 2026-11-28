"""NN -> AC-3 conflict check -> correction Search -> CSP solve."""
from dataclasses import dataclass
import random
from csp.sudoku_csp import grid_to_domains, ac3, duplicate_pairs, solve, cell_name
from search.correction_search import correct_and_solve, random_correct_and_solve, SearchResult
from integration.reader import read_mosaic


@dataclass
class PipelineResult:
    read_grid: list
    probs: object
    ac3_ok: bool
    ac3_conflict: object        # (cell, cell) or None
    conflicts: list             # duplicate pairs in the first reading
    search: SearchResult
    solved: bool
    message: str


def solve_mosaic(model, cells, correction="nn", algo="ucs", goal="solvable", max_corrections=3,
                 max_expansions=3000, rng=None, trace=False, random_budget=500):
    """correction: 'nn' (NN-guided search), 'random', or 'none' (NN off / no correction)."""
    grid, probs = read_mosaic(model, cells)
    doms = grid_to_domains(grid)
    ok, conf = ac3(doms)
    conflicts = duplicate_pairs(grid)
    if correction == "nn":
        res = correct_and_solve(grid, probs, algo=algo, max_corrections=max_corrections, goal=goal,
                                max_expansions=max_expansions, trace=trace)
    elif correction == "random":
        res = random_correct_and_solve(grid, rng or random.Random(0), budget=random_budget,
                                       max_corrections=max_corrections, goal=goal)
    else:
        res = correct_and_solve(grid, probs, algo="ucs", max_corrections=0, goal=goal)
    if res.status == "solved":
        msg = "SOLVED" + (f" after {len(res.corrections)} correction(s)" if res.corrections else " (no correction needed)")
    else:
        msg = res.message or "UNREADABLE"
    return PipelineResult(grid, probs, ok, conf, conflicts, res, res.status == "solved", msg)


def format_grid(g, mark=()):
    lines = []
    for r in range(9):
        row = ""
        for c in range(9):
            v = g[r * 9 + c]
            s = str(v) if v else "."
            row += (f"[{s}]" if r * 9 + c in mark else f" {s} ")
            if c in (2, 5):
                row += "|"
        lines.append(row)
        if r in (2, 5):
            lines.append("-" * 31)
    return "\n".join(lines)
