"""Sudoku as a CSP: 81 variables, domains {1..9}, "all different" per row/column/box
expressed as binary != constraints between peers.

Switchable parts (all independent):
  use_ac3 : run AC-3 once before search (root arc consistency)
  use_fc  : Forward Checking after every assignment
  order   : 'static' (row-major) or 'mrv' (fewest legal values first)
With both switches off this is plain Backtracking (consistency checked against
already-assigned peers only).

Domains are 9-bit masks: bit (d-1) set  <=>  digit d still possible.
"""
from collections import deque
from dataclasses import dataclass, field


def _build_peers():
    peers = []
    for c in range(81):
        r, col = divmod(c, 9)
        s = set()
        for k in range(9):
            s.add(r * 9 + k)
            s.add(k * 9 + col)
        br, bc = r // 3 * 3, col // 3 * 3
        for i in range(3):
            for j in range(3):
                s.add((br + i) * 9 + bc + j)
        s.discard(c)
        peers.append(tuple(sorted(s)))
    return tuple(peers)


PEERS = _build_peers()
BIT = tuple(1 << i for i in range(9))
FULL = 0x1FF
UNITS = ([[r * 9 + c for c in range(9)] for r in range(9)]
         + [[r * 9 + c for r in range(9)] for c in range(9)]
         + [[(br + i) * 9 + bc + j for i in range(3) for j in range(3)]
            for br in (0, 3, 6) for bc in (0, 3, 6)])


def cell_name(c):
    return f"r{c // 9 + 1}c{c % 9 + 1}"


@dataclass
class CSPStats:
    assignments: int = 0     # values tried (variable := value)
    backtracks: int = 0      # assignments that were undone
    prunings: int = 0        # domain values removed by Forward Checking
    ac3_revisions: int = 0   # arcs revised by AC-3
    ac3_removed: int = 0     # domain values removed by AC-3

    def add(self, o):
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(o, k))


@dataclass
class CSPResult:
    status: str                      # 'solved' | 'no_solution' | 'limit'
    solution: list = None
    solutions_found: int = 0
    stats: CSPStats = field(default_factory=CSPStats)
    reason: str = ""
    domains: list = None             # domains after the root step (for plots)


class _Limit(Exception):
    pass


def ac3(domains, stats=None):
    """AC-3 for the binary != constraints.  Modifies `domains` in place.
    Returns (ok, conflict) where conflict = (x, y) cells whose arc emptied a domain.
    For a != constraint, value a of X has no support iff D(Y) == {a}."""
    q = deque((x, y) for x in range(81) for y in PEERS[x])
    while q:
        x, y = q.popleft()
        if stats is not None:
            stats.ac3_revisions += 1
        dy = domains[y]
        if dy & (dy - 1) == 0 and domains[x] & dy:      # D(y) is a singleton
            domains[x] &= ~dy
            if stats is not None:
                stats.ac3_removed += 1
            if domains[x] == 0:
                return False, (x, y)
            for z in PEERS[x]:
                if z != y:
                    q.append((z, x))
    return True, None


def grid_to_domains(grid):
    return [BIT[v - 1] if v else FULL for v in grid]


def duplicate_pairs(grid):
    """All pairs of cells sharing a unit and holding the same digit."""
    out = []
    for unit in UNITS:
        seen = {}
        for c in unit:
            v = grid[c]
            if v:
                seen.setdefault(v, []).append(c)
        for cells in seen.values():
            for i in range(len(cells)):
                for j in range(i + 1, len(cells)):
                    out.append((cells[i], cells[j]))
    return out


def solve(grid, use_fc=True, use_ac3=True, order="static", max_solutions=1,
          node_limit=None, rng=None):
    """Solve a 81-list (0 = blank).  Returns CSPResult."""
    stats = CSPStats()
    vals = list(grid)
    doms = grid_to_domains(grid)

    # ---- root step -------------------------------------------------------
    if use_ac3:
        ok, conf = ac3(doms, stats)
        if not ok:
            x, y = conf
            return CSPResult("no_solution", None, 0, stats,
                             f"AC-3 emptied the domain of {cell_name(x)} "
                             f"(conflict with {cell_name(y)})", doms)
    elif use_fc:
        for c in range(81):
            if grid[c]:
                for p in PEERS[c]:
                    if grid[p] == grid[c]:
                        return CSPResult("no_solution", None, 0, stats,
                                         f"{cell_name(c)} and {cell_name(p)} hold the same digit", doms)
                    if not grid[p] and doms[p] & BIT[grid[c] - 1]:
                        doms[p] &= ~BIT[grid[c] - 1]
                        stats.prunings += 1
                        if doms[p] == 0:
                            return CSPResult("no_solution", None, 0, stats,
                                             f"Forward checking emptied {cell_name(p)}", doms)
    else:
        for a, b in duplicate_pairs(grid):
            return CSPResult("no_solution", None, 0, stats,
                             f"{cell_name(a)} and {cell_name(b)} hold the same digit", doms)

    root_doms = list(doms)
    blanks = [c for c in range(81) if not grid[c]]
    found = []

    def avail(c):
        if use_fc:
            return doms[c]
        m = doms[c]
        for p in PEERS[c]:
            v = vals[p]
            if v:
                m &= ~BIT[v - 1]
        return m

    def pick(k):
        if order == "static":
            return blanks[k]
        best, bc = 10, -1
        for c in blanks:
            if not vals[c]:
                n = avail(c).bit_count()
                if n < best:
                    best, bc = n, c
                    if n <= 1:
                        break
        return bc

    def rec(k):
        if k == len(blanks):
            found.append(list(vals))
            return len(found) >= max_solutions
        c = pick(k)
        mask = avail(c)
        digits = [d for d in range(1, 10) if mask & BIT[d - 1]]
        if rng is not None:
            rng.shuffle(digits)
        for d in digits:
            stats.assignments += 1
            if node_limit is not None and stats.assignments > node_limit:
                raise _Limit
            vals[c] = d
            if use_fc:
                b = BIT[d - 1]
                trail, ok = [], True
                for p in PEERS[c]:
                    if not vals[p] and doms[p] & b:
                        doms[p] &= ~b
                        trail.append(p)
                        stats.prunings += 1
                        if doms[p] == 0:
                            ok = False
                            break
                old = doms[c]
                doms[c] = b
                stop = ok and rec(k + 1)
                for p in trail:
                    doms[p] |= b
                doms[c] = old
            else:
                stop = rec(k + 1)
            if stop:
                return True
            vals[c] = 0
            stats.backtracks += 1
        return False

    try:
        rec(0)
    except _Limit:
        return CSPResult("limit", None, len(found), stats,
                         f"node limit {node_limit} reached", root_doms)
    if found:
        return CSPResult("solved", found[0], len(found), stats, "", root_doms)
    return CSPResult("no_solution", None, 0, stats,
                     "search exhausted: no assignment satisfies all constraints", root_doms)


def is_valid_solution(sol, puzzle=None):
    if sol is None or len(sol) != 81:
        return False
    for u in UNITS:
        if sorted(sol[c] for c in u) != list(range(1, 10)):
            return False
    if puzzle is not None:
        return all(not puzzle[c] or puzzle[c] == sol[c] for c in range(81))
    return True
