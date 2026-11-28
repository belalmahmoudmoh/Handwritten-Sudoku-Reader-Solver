"""Integrated demo.  python run_demo.py [--seed 3 --misreads 2 --givens 30 --algo ucs
                                        --correction nn|random|none --trace]
Shows: input mosaic, NN reading, AC-3 conflict, correction search, final CSP solution,
BT vs BT+FC vs BT+FC+AC-3 counters, and saves results/demo.png."""
import argparse, os, random, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from nn.model import MLP
from data.puzzles import Pools, make_puzzle, make_mosaic, stitch
from csp.sudoku_csp import solve, ac3, grid_to_domains, cell_name, FULL
from integration.pipeline import solve_mosaic, format_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--misreads", type=int, default=2)
    ap.add_argument("--givens", type=int, default=30)
    ap.add_argument("--algo", default="ucs", choices=["ucs", "greedy", "astar"])
    ap.add_argument("--correction", default="nn", choices=["nn", "random", "none"])
    ap.add_argument("--goal", default="solvable", choices=["solvable", "unique"])
    ap.add_argument("--trace", action="store_true", help="print the search trace")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "demo.png"))
    a = ap.parse_args()

    d = np.load(os.path.join(ROOT, "data", "processed", "mnist19.npz"))
    net = MLP.load(os.path.join(ROOT, "nn", "weights.npz"))
    pools = Pools(net, d["X_test"], d["y_test"])
    rng = random.Random(a.seed)
    puzzle, truth = make_puzzle(rng, a.givens)
    cells, injected = make_mosaic(puzzle, pools, rng, a.misreads)

    print("=" * 60, "\nINPUT  (handwritten mosaic -> results/demo.png, panel A)")
    print(f"seed={a.seed}  givens={a.givens}  injected misreads={[cell_name(c) for c in injected]}")
    print("true puzzle (hidden from the system):")
    print(format_grid(puzzle, injected))

    out = solve_mosaic(net, cells, correction=a.correction, algo=a.algo, goal=a.goal,
                       rng=random.Random(a.seed), trace=a.trace)
    print("\n1) NN READING (blank cells found by brightness rule)")
    print(format_grid(out.read_grid, {c for c in range(81) if out.read_grid[c] != puzzle[c]}))
    print("\n2) AC-3 ON THE READING:", "no empty domain" if out.ac3_ok else
          f"CONFLICT {cell_name(out.ac3_conflict[0])} vs {cell_name(out.ac3_conflict[1])}")
    print("   duplicate-digit pairs:", [(cell_name(x), cell_name(y)) for x, y in out.conflicts] or "none")

    s = out.search
    print(f"\n3) SEARCH ({a.correction}, {a.algo}): expanded={s.stats.expanded} generated={s.stats.generated} "
          f"CSP goal tests={s.stats.goal_tests}")
    if a.trace:
        for t in s.trace[:25]:
            print("   ", *t)
    for c in s.corrections:
        print(f"   correction {cell_name(c.cell)}: read {c.read} -> {c.new}  cost {c.cost:.2f}")
    print("\n4) RESULT:", out.message)
    if out.solved:
        print(format_grid(s.solution))
        print("   exact solution recovered:", s.solution == truth)
        cs = s.stats.csp
        print(f"   CSP totals: assignments={cs.assignments} backtracks={cs.backtracks} "
              f"FC prunings={cs.prunings} AC-3 removals={cs.ac3_removed}")
    else:
        print("   NO SOLUTION: the sudoku could not be read into a solvable puzzle.")

    # CSP pruning with / without FC and AC-3 on the (corrected) puzzle
    target = s.grid if out.solved else out.read_grid
    configs = [("BT", False, False), ("BT+FC", True, False), ("BT+FC+AC-3", True, True)]
    rows = []
    print("\n5) CSP PRUNING on the final puzzle (static order, limit 200k):")
    for name, fc, ac in configs:
        r = solve(target, use_fc=fc, use_ac3=ac, order="static", node_limit=200000)
        rows.append((name, r.stats.assignments, r.stats.backtracks, r.status))
        print(f"   {name:11s} assignments={r.stats.assignments:7d} backtracks={r.stats.backtracks:7d} "
              f"prunings={r.stats.prunings:6d} ac3_removed={r.stats.ac3_removed:4d}  [{r.status}]")

    # ---------------- figure ----------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    A = ax[0, 0]
    A.imshow(stitch(cells), cmap="gray_r")
    for k in range(10):
        A.axhline(k * 28 - .5, color="gray", lw=.4 + (k % 3 == 0)); A.axvline(k * 28 - .5, color="gray", lw=.4 + (k % 3 == 0))
    inconf = {x for p in out.conflicts for x in p}
    for c in inconf:
        A.add_patch(Rectangle(((c % 9) * 28 - .5, (c // 9) * 28 - .5), 28, 28, fill=False, ec="red", lw=2))
    for cr in s.corrections:
        A.add_patch(Rectangle(((cr.cell % 9) * 28 - .5, (cr.cell // 9) * 28 - .5), 28, 28, fill=False, ec="limegreen", lw=3))
    A.set_title("A  Input mosaic (red = conflict, green = corrected)"); A.axis("off")

    B = ax[0, 1]
    conf = np.array([[out.probs[r * 9 + c].max() if out.read_grid[r * 9 + c] else np.nan for c in range(9)] for r in range(9)])
    im = B.imshow(conf, vmin=0.3, vmax=1, cmap="viridis")
    for c in range(81):
        if out.read_grid[c]:
            B.text(c % 9, c // 9, out.read_grid[c], ha="center", va="center", color="w" if conf[c // 9, c % 9] < .8 else "k", fontsize=9)
    plt.colorbar(im, ax=B, fraction=.046); B.set_title("B  NN reading: confidence of read digit"); B.set_xticks([]); B.set_yticks([])

    C = ax[0, 2]
    if s.history:
        C.step([h[0] for h in s.history], [h[1] for h in s.history], where="post")
    C.set_xlabel("expansion number"); C.set_ylabel("cost g of node popped")
    C.set_title(f"C  Search ({a.algo}): cost frontier; {s.stats.goal_tests} CSP goal tests")

    def dom_map(grid):
        dm = grid_to_domains(grid); ok, conf = ac3(dm)
        return np.array([[bin(dm[r * 9 + c]).count("1") for c in range(9)] for r in range(9)]), ok

    for col, (title, g) in enumerate([("D  Domain sizes after AC-3: first reading", out.read_grid),
                                      ("E  Domain sizes after AC-3: final puzzle", target)]):
        m, ok = dom_map(g)
        X = ax[1, col]
        X.imshow(m, cmap="RdYlGn_r", vmin=0, vmax=9)
        for r in range(9):
            for c in range(9):
                X.text(c, r, m[r, c], ha="center", va="center", fontsize=8)
        X.set_title(title + ("" if ok else "  (WIPE-OUT)")); X.set_xticks([]); X.set_yticks([])
    F = ax[1, 2]
    F.bar([r[0] for r in rows], [max(1, r[1]) for r in rows], color=["#c44", "#fa4", "#4a8"])
    F.set_yscale("log"); F.set_ylim(bottom=1); F.set_ylabel("assignments (log)")
    for i, r in enumerate(rows):
        F.text(i, max(1, r[1]), str(r[1]), ha="center", va="bottom"); F.set_title("F  CSP work: BT vs +FC vs +FC+AC-3")
    fig.suptitle(f"Handwritten Sudoku: seed {a.seed}, {a.misreads} injected misread(s), correction={a.correction}", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("\nplot saved to", a.out)


if __name__ == "__main__":
    main()
