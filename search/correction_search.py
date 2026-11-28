"""Search over sets of digit corrections.

State  : set of (cell, new_digit) corrections applied to the first reading (each cell at most once)
Action : change one not-yet-corrected cell to one of its top-n alternative digits
Cost   : log p(read digit) - log p(new digit)  >= 0   (read digit is the arg-max)
Goal   : corrected puzzle is solvable by the CSP (or has exactly one solution)
Limits : max_corrections (default 3), max_expansions

Algorithms
  ucs    : order by g                (finds the cheapest correction set)
  greedy : order by h, ties by g
  astar  : order by g + h, with h(state) = max over duplicate-digit conflicts of the cheapest
           single change of an un-corrected cell in that conflict (admissible: every
           solution must change at least one cell of each conflicting pair)
"""
import heapq, itertools, math
from dataclasses import dataclass, field
from csp.sudoku_csp import solve, CSPStats, duplicate_pairs, cell_name


@dataclass
class Correction:
    cell: int
    read: int
    new: int
    cost: float


@dataclass
class SearchStats:
    expanded: int = 0
    generated: int = 0
    goal_tests: int = 0
    csp: CSPStats = field(default_factory=CSPStats)


@dataclass
class SearchResult:
    status: str                      # 'solved' | 'unreadable'
    corrections: list
    total_cost: float
    grid: list                       # corrected grid
    solution: list
    stats: SearchStats
    message: str = ""
    history: list = field(default_factory=list)   # (expansion no., g of popped node)
    trace: list = field(default_factory=list)
    least_confident: list = field(default_factory=list)


def least_confident_cells(read_grid, probs, k=5):
    cells = [c for c in range(81) if read_grid[c]]
    cells.sort(key=lambda c: probs[c].max())
    return [(c, float(probs[c].max())) for c in cells[:k]]


def make_goal_test(goal, stats, csp_node_limit, csp_kwargs=None):
    kw = dict(use_fc=True, use_ac3=True, order="mrv")
    kw.update(csp_kwargs or {})

    def test(grid):
        stats.goal_tests += 1
        r = solve(grid, max_solutions=2 if goal == "unique" else 1, node_limit=csp_node_limit, **kw)
        stats.csp.add(r.stats)
        ok = r.solutions_found == 1 if goal == "unique" else r.solutions_found >= 1
        return ok, r
    return test


def correct_and_solve(read_grid, probs, algo="ucs", max_corrections=3, goal="solvable", n_alt=3,
                      max_expansions=3000, csp_node_limit=20000, trace=False, csp_kwargs=None):
    stats = SearchStats()
    goal_test = make_goal_test(goal, stats, csp_node_limit, csp_kwargs)
    log = lambda *a: trace and len(res_trace) < 300 and res_trace.append(a)
    res_trace, history = [], []

    # per-cell alternatives sorted by cost
    alts, min_alt = {}, {}
    for c in range(81):
        if not read_grid[c]:
            continue
        p = probs[c]
        r = read_grid[c] - 1
        order = [d for d in sorted(range(9), key=lambda d: -p[d]) if d != r][:n_alt]
        alts[c] = [(d + 1, max(0.0, math.log(max(p[r], 1e-12)) - math.log(max(p[d], 1e-12)))) for d in order]
        min_alt[c] = alts[c][0][1]

    def apply(state):
        g = list(read_grid)
        for c, d in state:
            g[c] = d
        return g

    def h_of(state, grid):
        if algo == "ucs":
            return 0.0
        done = {c for c, _ in state}
        budget_left = len(state) < max_corrections
        h = 0.0
        for a, b in duplicate_pairs(grid):
            opts = [min_alt[x] for x in (a, b) if x not in done]
            if not opts or not budget_left:
                return math.inf                          # conflict can no longer be repaired
            h = max(h, min(opts))
        return h

    def finish(state, g, r):
        corr = [Correction(c, read_grid[c], d, next(k for dd, k in alts[c] if dd == d))
                for c, d in sorted(state)]
        return SearchResult("solved", corr, g, apply(state), r.solution, stats, "", history, res_trace)

    counter = itertools.count()
    start = ()
    heap = [(0.0, 0.0, next(counter), 0.0, start)]       # (priority, tiebreak, id, g, state)
    best_g = {start: 0.0}
    closed = set()
    reason = "search space exhausted"
    while heap:
        prio, _, _, g, state = heapq.heappop(heap)
        if g > best_g.get(state, math.inf) + 1e-12:
            continue                                    # stale entry
        if algo == "greedy" and state in closed:
            continue
        closed.add(state)
        history.append((stats.expanded, g))
        grid = apply(state)
        ok, r = goal_test(grid)
        log("pop", [(cell_name(c), d) for c, d in state], round(g, 3), "goal" if ok else r.reason[:60])
        if ok:
            return finish(state, g, r)
        stats.expanded += 1
        if stats.expanded >= max_expansions:
            reason = f"expansion limit {max_expansions} reached"
            break
        if len(state) >= max_corrections:
            continue
        done = {c for c, _ in state}
        for c, options in alts.items():
            if c in done:
                continue
            for d, cost in options:
                ns = tuple(sorted(state + ((c, d),)))
                ng = g + cost
                if ng >= best_g.get(ns, math.inf) - 1e-12 and ns in best_g:
                    continue
                ngrid = list(grid)
                ngrid[c] = d
                h = h_of(ns, ngrid)
                if h == math.inf:
                    continue
                best_g[ns] = ng
                stats.generated += 1
                if algo == "ucs":
                    key = (ng, 0.0)
                elif algo == "greedy":
                    key = (h, ng)
                else:
                    key = (ng + h, ng)
                heapq.heappush(heap, (key[0], key[1], next(counter), ng, ns))
    lc = least_confident_cells(read_grid, probs)
    msg = (f"UNREADABLE: no solvable puzzle within {max_corrections} corrections "
           f"({reason}; {stats.expanded} states expanded). Least confident cells: "
           + ", ".join(f"{cell_name(c)} (p={p:.2f})" for c, p in lc))
    return SearchResult("unreadable", [], math.inf, list(read_grid), None, stats, msg, history, res_trace, lc)


def random_correct_and_solve(read_grid, rng, budget=500, max_corrections=3, goal="solvable",
                             csp_node_limit=20000, csp_kwargs=None):
    """Baseline: try random correction sets (random cells, random other digit) until solvable."""
    stats = SearchStats()
    goal_test = make_goal_test(goal, stats, csp_node_limit, csp_kwargs)
    ok, r = goal_test(read_grid)
    if ok:
        return SearchResult("solved", [], 0.0, list(read_grid), r.solution, stats)
    cells = [c for c in range(81) if read_grid[c]]
    for _ in range(budget - 1):
        k = rng.randint(1, max_corrections)
        g = list(read_grid)
        corr = []
        for c in rng.sample(cells, k):
            d = rng.choice([x for x in range(1, 10) if x != read_grid[c]])
            corr.append(Correction(c, read_grid[c], d, float("nan")))
            g[c] = d
        ok, r = goal_test(g)
        if ok:
            return SearchResult("solved", corr, float("nan"), g, r.solution, stats)
    return SearchResult("unreadable", [], math.inf, list(read_grid), None, stats,
                        f"UNREADABLE: random correction found nothing in {budget} tries")
