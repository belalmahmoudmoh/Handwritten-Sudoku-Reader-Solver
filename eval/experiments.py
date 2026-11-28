"""The three experiments.  python -m eval.experiments [--seeds 5 --per-seed 20 --only 1,2,3]

Exp 1  UCS vs Greedy vs A*          : nodes, cost, recovery rate for 0-4 misreads
Exp 2  BT vs BT+FC vs BT+FC+AC-3    : CSP work on puzzles with 25 / 30 / 35 givens
Exp 3  NN-guided vs none vs random  : exact-solution recovery for 0-4 misreads
Every number is mean +- std over seeds (puzzles are re-generated per seed)."""
import argparse, os, random, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
from nn.model import MLP
from data.puzzles import Pools, make_puzzle, make_mosaic, hash_seed
from csp.sudoku_csp import solve
from integration.reader import read_mosaic
from search.correction_search import correct_and_solve, random_correct_and_solve

MISREADS = [0, 1, 2, 3, 4]
MAX_CORR, MAX_EXP, RANDOM_BUDGET, CSP_LIMIT_EXP2 = 3, 3000, 500, 50000


def mean_std(df, by, cols):
    """per-seed mean first, then mean/std across seeds."""
    per_seed = df.groupby(by + ["seed"])[cols].mean().reset_index()
    g = per_seed.groupby(by)[cols]
    return g.mean(), g.std(ddof=1)


def fmt(m, s, nd=2):
    return m.round(nd).astype(str) + " ± " + s.round(nd).astype(str)


def run_correction_experiments(net, pools, seeds, per_seed, givens=30):
    rows = []
    t0 = time.time()
    for seed in range(seeds):
        for i in range(per_seed):
            rng = random.Random(hash_seed((seed, i, givens)))
            puz, truth = make_puzzle(rng, givens)
            for m in MISREADS:
                mrng = random.Random(hash_seed((seed, i, givens, m, 99)))
                cells, inj = make_mosaic(puz, pools, mrng, m)
                grid, probs = read_mosaic(net, cells)
                methods = [("ucs", None), ("greedy", None), ("astar", None), ("random", None), ("none", None)]
                for name, _ in methods:
                    t = time.time()
                    if name in ("ucs", "greedy", "astar"):
                        r = correct_and_solve(grid, probs, algo=name, max_corrections=MAX_CORR, max_expansions=MAX_EXP)
                    elif name == "random":
                        r = random_correct_and_solve(grid, random.Random(hash_seed((seed, i, m, 5))),
                                                     budget=RANDOM_BUDGET, max_corrections=MAX_CORR)
                    else:
                        r = correct_and_solve(grid, probs, algo="ucs", max_corrections=0)
                    rows.append(dict(seed=seed, puzzle=i, misreads=m, method=name,
                                     solved=float(r.status == "solved"),
                                     exact=float(r.status == "solved" and r.solution == truth),
                                     expanded=r.stats.expanded, generated=r.stats.generated,
                                     goal_tests=r.stats.goal_tests,
                                     cost=(r.total_cost if r.status == "solved" and r.total_cost == r.total_cost else np.nan),
                                     n_corr=len(r.corrections), time=time.time() - t))
        print(f"  seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def exp1_exp3(net, pools, seeds, per_seed, which):
    df = run_correction_experiments(net, pools, seeds, per_seed)
    df.to_csv(os.path.join(RES, "raw_correction.csv"), index=False)
    out = {}
    if 1 in which:
        d = df[df.method.isin(["ucs", "greedy", "astar"])]
        m, s = mean_std(d, ["method", "misreads"], ["exact", "solved", "expanded", "generated", "cost", "time"])
        tab = pd.DataFrame({"exact-recovery": fmt(m.exact, s.exact, 3), "solvable": fmt(m.solved, s.solved, 3),
                            "expanded": fmt(m.expanded, s.expanded, 1), "generated": fmt(m.generated, s.generated, 0),
                            "cost found": fmt(m.cost, s.cost, 2), "time s": fmt(m.time, s.time, 3)})
        tab.to_csv(os.path.join(RES, "exp1_table.csv")); open(os.path.join(RES, "exp1_table.md"), "w").write(tab.to_markdown())
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for meth, c in zip(["ucs", "greedy", "astar"], ["C0", "C1", "C2"]):
            for k, (col, ttl) in enumerate([("exact", "Exact-solution recovery rate"), ("expanded", "Nodes expanded (mean)"),
                                            ("cost", "Cost of correction set found")]):
                mm, ss = m.loc[meth][col], s.loc[meth][col]
                ax[k].errorbar(mm.index + (["ucs", "greedy", "astar"].index(meth) - 1) * .06, mm, ss, marker="o", label=meth, color=c, capsize=3)
                ax[k].set_title(ttl); ax[k].set_xlabel("injected misreads")
        ax[1].set_yscale("log"); ax[0].legend(); fig.tight_layout()
        fig.savefig(os.path.join(RES, "exp1_search.png"), dpi=120); plt.close(fig)
        out[1] = tab
    if 3 in which:
        d = df[df.method.isin(["ucs", "random", "none"])].copy()
        d["method"] = d.method.replace({"ucs": "NN-guided (UCS)"})
        m, s = mean_std(d, ["method", "misreads"], ["exact", "solved", "goal_tests"])
        tab = pd.DataFrame({"exact-recovery": fmt(m.exact, s.exact, 3), "solvable": fmt(m.solved, s.solved, 3),
                            "CSP calls": fmt(m.goal_tests, s.goal_tests, 1)})
        tab.to_csv(os.path.join(RES, "exp3_table.csv")); open(os.path.join(RES, "exp3_table.md"), "w").write(tab.to_markdown())
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for meth, c in zip(["NN-guided (UCS)", "random", "none"], ["C0", "C3", "C7"]):
            ax.errorbar(m.loc[meth].exact.index, m.loc[meth].exact, s.loc[meth].exact, marker="o", label=meth, color=c, capsize=3)
        ax.set_xlabel("injected misreads"); ax.set_ylabel("exact-solution recovery rate"); ax.legend()
        ax.set_title("Exp 3: NN-guided vs random vs no correction"); fig.tight_layout()
        fig.savefig(os.path.join(RES, "exp3_nn_vs_random.png"), dpi=120); plt.close(fig)
        out[3] = tab
    return out


def exp2(seeds, per_seed):
    configs = [("BT", dict(use_fc=False, use_ac3=False)), ("BT+FC", dict(use_fc=True, use_ac3=False)),
               ("BT+FC+AC-3", dict(use_fc=True, use_ac3=True)), ("BT+FC+AC-3 +MRV", dict(use_fc=True, use_ac3=True, order="mrv"))]
    rows, t0 = [], time.time()
    for seed in range(seeds):
        for n in (25, 30, 35):
            for i in range(per_seed):
                puz, truth = make_puzzle(random.Random(hash_seed((seed, i, n, 2))), n)
                for name, kw in configs:
                    kw = dict(kw); kw.setdefault("order", "static")
                    t = time.time()
                    r = solve(puz, node_limit=CSP_LIMIT_EXP2, **kw)
                    rows.append(dict(seed=seed, givens=n, config=name, assignments=r.stats.assignments,
                                     backtracks=r.stats.backtracks, prunings=r.stats.prunings + r.stats.ac3_removed,
                                     finished=float(r.status == "solved" and r.solution == truth), time=time.time() - t))
        print(f"  seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "raw_csp.csv"), index=False)
    m, s = mean_std(df, ["givens", "config"], ["assignments", "backtracks", "prunings", "finished", "time"])
    tab = pd.DataFrame({"assignments": fmt(m.assignments, s.assignments, 0), "backtracks": fmt(m.backtracks, s.backtracks, 0),
                        "values pruned": fmt(m.prunings, s.prunings, 0), "finished (<=50k)": fmt(m.finished, s.finished, 2),
                        "time s": fmt(m.time, s.time, 3)})
    tab.to_csv(os.path.join(RES, "exp2_table.csv")); open(os.path.join(RES, "exp2_table.md"), "w").write(tab.to_markdown())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = [c[0] for c in configs]
    for k, col, ttl in [(0, "assignments", "Assignments (mean, capped at 50k)"), (1, "backtracks", "Backtracks (mean)")]:
        for j, nme in enumerate(names):
            mm = [m.loc[(n, nme)][col] for n in (25, 30, 35)]
            ss = [s.loc[(n, nme)][col] for n in (25, 30, 35)]
            ax[k].bar(np.arange(3) + j * .2 - .3, mm, .2, yerr=ss, label=nme, capsize=2)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(["25 givens", "30 givens", "35 givens"])
        ax[k].set_yscale("log"); ax[k].set_title(ttl)
    ax[0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp2_csp.png"), dpi=120); plt.close(fig)
    return tab


def exp4_unique(net, pools, seeds, per_seed, givens=30):
    """Supplement: goal 'solvable' vs goal 'exactly one solution' (UCS)."""
    rows = []
    for seed in range(seeds):
        for i in range(per_seed):
            puz, truth = make_puzzle(random.Random(hash_seed((seed, i, givens))), givens)
            for m in (1, 2, 3):
                cells, _ = make_mosaic(puz, pools, random.Random(hash_seed((seed, i, givens, m, 99))), m)
                grid, probs = read_mosaic(net, cells)
                for goal in ("solvable", "unique"):
                    r = correct_and_solve(grid, probs, algo="ucs", goal=goal, max_corrections=MAX_CORR, max_expansions=MAX_EXP)
                    rows.append(dict(seed=seed, misreads=m, goal=goal, solved=float(r.status == "solved"),
                                     exact=float(r.status == "solved" and r.solution == truth),
                                     expanded=r.stats.expanded, goal_tests=r.stats.goal_tests))
    df = pd.DataFrame(rows)
    m, s = mean_std(df, ["goal", "misreads"], ["exact", "solved", "expanded"])
    tab = pd.DataFrame({"exact-recovery": fmt(m.exact, s.exact, 3), "solved": fmt(m.solved, s.solved, 3),
                        "expanded": fmt(m.expanded, s.expanded, 1)})
    tab.to_csv(os.path.join(RES, "exp4_unique_table.csv")); open(os.path.join(RES, "exp4_unique_table.md"), "w").write(tab.to_markdown())
    return tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--per-seed", type=int, default=20)
    ap.add_argument("--only", default="1,2,3")
    a = ap.parse_args()
    which = {int(x) for x in a.only.split(",")}
    os.makedirs(RES, exist_ok=True)
    net = MLP.load(os.path.join(ROOT, "nn", "weights.npz"))
    d = np.load(os.path.join(ROOT, "data", "processed", "mnist19.npz"))
    pools = Pools(net, d["X_test"], d["y_test"])
    if which & {1, 3}:
        print("Exp 1 + 3 ...")
        for k, t in exp1_exp3(net, pools, a.seeds, a.per_seed, which).items():
            print(f"\n== Experiment {k}\n{t.to_string()}")
    if 4 in which:
        print("Supplement: uniqueness goal ...")
        print(exp4_unique(net, pools, a.seeds, a.per_seed).to_string())
    if 2 in which:
        print("Exp 2 ...")
        print(exp2(a.seeds, a.per_seed).to_string())
