# P7 Report - Handwritten Sudoku Reader and Solver

## 1. Problem
A Sudoku is given as a 9x9 mosaic of handwritten MNIST digits. A digit classifier sometimes misreads a digit,
which usually makes the puzzle unsolvable. The system must (i) read the grid, (ii) detect that it is broken,
(iii) find the most likely set of misreads, and (iv) solve the corrected puzzle. If nothing within 3 corrections
works, it reports **UNREADABLE** and lists the least confident cells.
Scope: puzzles and mosaics are *generated* from real MNIST digits (see `docs/data_dictionary.md`); this is not photographed real-world Sudoku.

## 2. Design
```
mosaic -> blank rule + NN -> AC-3 (conflict?) -> Search over corrections <-> CSP goal test -> solution
```
* **NN** gives a probability vector per cell; probabilities become costs.
* **Search** state = set of corrections (each cell changed at most once, max 3, only to one of the 3 most probable alternative digits). Cost of changing cell c from read digit r to a is `log p(r) - log p(a) >= 0`. Goal = CSP says the corrected puzzle is solvable (optionally: exactly one solution).
* **CSP** 81 variables, domains 1-9, binary `!=` constraints between peers. Backtracking, Forward Checking and AC-3 are independent switches; variable order is `static` (row-major) or `mrv`. Counters: assignments, backtracks, FC prunings, AC-3 revisions/removals.
* **Cooperation**: AC-3 first shows the conflict (two equal givens empty a domain). Search proposes the cheapest correction set; the CSP accepts or rejects it; UCS guarantees that the first accepted set is the cheapest one.

## 3. Neural network
MLP 784-256-128-9 (ReLU), NumPy + Adam, 15 epochs, best epoch by validation NLL, then temperature scaling (T = 1.28, fitted on validation only). Digit 0 is removed. Split: 45,078 train / 8,999 validation / 9,020 official test images (writers differ between train and test).

| Model (test) | Accuracy | NLL | ECE |
|---|---|---|---|
| Logistic regression (baseline; did not fully converge in 200 iterations) | 0.9225 | 0.283 | 0.0082 |
| MLP, raw softmax | 0.9790 | 0.0716 | 0.0062 |
| **MLP + temperature scaling** | **0.9790** | **0.0680** | **0.0016** |

Confusion matrix: `results/nn_confusion.png`; reliability diagram: `results/nn_calibration.png`.
Temperature scaling does not change the arg-max, so accuracy is unchanged, but costs become better calibrated, which is what the search needs.

## 4. Search
Algorithms: **UCS** (priority g), **Greedy** (priority h, ties g), **A\*** (g+h). Heuristic: for every pair of cells holding the same digit in a unit, at least one of them must change; its cost is at least the cheapest alternative of an un-corrected cell of that pair; h = max over pairs (infinite if a conflict can no longer be repaired, so such states are pruned). It is admissible by that argument (re-expansion is allowed because consistency is not proved). Empirically A* returned exactly the UCS cost in all 400 runs with 0-3 misreads, and a unit test checks UCS against brute force on a small problem.

### Experiment 1 - UCS vs Greedy vs A\* (30 givens, 5 seeds x 20 puzzles, mean ± std across seeds)
|               | exact-recovery   | solvable     | expanded       | generated        | cost found   | time s        |
|:--------------|:-----------------|:-------------|:---------------|:-----------------|:-------------|:--------------|
| ('astar', 0)  | 1.0 ± 0.0        | 1.0 ± 0.0    | 0.0 ± 0.0      | 0.0 ± 0.0        | 0.0 ± 0.0    | 0.002 ± 0.0   |
| ('astar', 1)  | 0.84 ± 0.074     | 1.0 ± 0.0    | 1.2 ± 0.3      | 102.0 ± 23.0     | 1.62 ± 0.26  | 0.006 ± 0.001 |
| ('astar', 2)  | 0.69 ± 0.108     | 1.0 ± 0.0    | 4.1 ± 1.0      | 301.0 ± 32.0     | 3.18 ± 0.37  | 0.016 ± 0.002 |
| ('astar', 3)  | 0.53 ± 0.104     | 1.0 ± 0.0    | 10.2 ± 3.1     | 479.0 ± 75.0     | 4.57 ± 0.78  | 0.034 ± 0.009 |
| ('astar', 4)  | 0.0 ± 0.0        | 0.74 ± 0.082 | 843.0 ± 220.1  | 1829.0 ± 297.0   | 6.53 ± 1.72  | 2.386 ± 0.662 |
| ('greedy', 0) | 1.0 ± 0.0        | 1.0 ± 0.0    | 0.0 ± 0.0      | 0.0 ± 0.0        | 0.0 ± 0.0    | 0.002 ± 0.001 |
| ('greedy', 1) | 0.84 ± 0.074     | 1.0 ± 0.0    | 1.1 ± 0.2      | 96.0 ± 16.0      | 1.62 ± 0.26  | 0.006 ± 0.001 |
| ('greedy', 2) | 0.65 ± 0.137     | 1.0 ± 0.0    | 4.4 ± 2.6      | 195.0 ± 14.0     | 3.51 ± 0.56  | 0.014 ± 0.004 |
| ('greedy', 3) | 0.49 ± 0.129     | 1.0 ± 0.0    | 4.0 ± 0.9      | 208.0 ± 28.0     | 5.3 ± 0.49   | 0.015 ± 0.003 |
| ('greedy', 4) | 0.0 ± 0.0        | 0.74 ± 0.082 | 798.7 ± 243.6  | 1221.0 ± 301.0   | 7.68 ± 2.09  | 2.252 ± 0.745 |
| ('ucs', 0)    | 1.0 ± 0.0        | 1.0 ± 0.0    | 0.0 ± 0.0      | 0.0 ± 0.0        | 0.0 ± 0.0    | 0.002 ± 0.0   |
| ('ucs', 1)    | 0.84 ± 0.074     | 1.0 ± 0.0    | 3.4 ± 1.6      | 274.0 ± 106.0    | 1.62 ± 0.26  | 0.004 ± 0.001 |
| ('ucs', 2)    | 0.69 ± 0.108     | 1.0 ± 0.0    | 17.0 ± 9.6     | 1158.0 ± 471.0   | 3.18 ± 0.37  | 0.01 ± 0.003  |
| ('ucs', 3)    | 0.53 ± 0.104     | 1.0 ± 0.0    | 90.2 ± 58.3    | 3904.0 ± 1788.0  | 4.57 ± 0.78  | 0.034 ± 0.024 |
| ('ucs', 4)    | 0.0 ± 0.0        | 0.66 ± 0.096 | 1190.8 ± 269.5 | 21589.0 ± 3790.0 | 5.28 ± 0.44  | 0.314 ± 0.082 |

Findings. (a) A\* finds the same cost as UCS with about 9x fewer expansions at 3 misreads (10 vs 90); Greedy expands about as few but pays a higher cost (5.30 vs 4.57) and recovers slightly fewer exact solutions. (b) At 4 misreads the 3-correction limit makes exact recovery impossible (0.0 by design); the "solvable" rates of 0.66-0.74 there are *wrong* puzzles that happen to be solvable. (c) At 4 misreads all three searches run into the expansion cap (3,000), so those node counts are lower bounds.

## 5. CSP
### Experiment 2 - BT vs BT+FC vs BT+FC+AC-3 (static row-major order, cap 50,000 assignments, 5 seeds x 20 puzzles)
|                         | assignments      | backtracks       | values pruned    | finished (<=50k)   | time s        |
|:------------------------|:-----------------|:-----------------|:-----------------|:-------------------|:--------------|
| (25, 'BT')              | 21027.0 ± 3734.0 | 20978.0 ± 3736.0 | 0.0 ± 0.0        | 0.75 ± 0.09        | 0.037 ± 0.007 |
| (25, 'BT+FC')           | 9716.0 ± 2870.0  | 9661.0 ± 2871.0  | 25897.0 ± 6759.0 | 0.95 ± 0.05        | 0.017 ± 0.005 |
| (25, 'BT+FC+AC-3')      | 6236.0 ± 2424.0  | 6181.0 ± 2425.0  | 16169.0 ± 6024.0 | 0.96 ± 0.04        | 0.013 ± 0.005 |
| (25, 'BT+FC+AC-3 +MRV') | 318.0 ± 77.0     | 262.0 ± 77.0     | 1306.0 ± 227.0   | 1.0 ± 0.0          | 0.003 ± 0.0   |
| (30, 'BT')              | 4574.0 ± 1835.0  | 4523.0 ± 1835.0  | 0.0 ± 0.0        | 0.99 ± 0.02        | 0.008 ± 0.003 |
| (30, 'BT+FC')           | 1367.0 ± 387.0   | 1316.0 ± 387.0   | 3615.0 ± 849.0   | 1.0 ± 0.0          | 0.002 ± 0.001 |
| (30, 'BT+FC+AC-3')      | 784.0 ± 603.0    | 733.0 ± 603.0    | 2060.0 ± 1377.0  | 1.0 ± 0.0          | 0.003 ± 0.001 |
| (30, 'BT+FC+AC-3 +MRV') | 83.0 ± 12.0      | 32.0 ± 12.0      | 510.0 ± 38.0     | 1.0 ± 0.0          | 0.002 ± 0.0   |
| (35, 'BT')              | 543.0 ± 134.0    | 497.0 ± 134.0    | 0.0 ± 0.0        | 1.0 ± 0.0          | 0.001 ± 0.0   |
| (35, 'BT+FC')           | 204.0 ± 37.0     | 158.0 ± 37.0     | 718.0 ± 93.0     | 1.0 ± 0.0          | 0.0 ± 0.0     |
| (35, 'BT+FC+AC-3')      | 78.0 ± 8.0       | 32.0 ± 8.0       | 429.0 ± 18.0     | 1.0 ± 0.0          | 0.002 ± 0.0   |
| (35, 'BT+FC+AC-3 +MRV') | 48.0 ± 1.0       | 2.0 ± 1.0        | 375.0 ± 2.0      | 1.0 ± 0.0          | 0.002 ± 0.0   |

Findings. FC cuts assignments about 2-3x and AC-3 as a root step cuts them again (30 givens: 4,574 -> 1,367 -> 784). Plain BT fails to finish within the cap on 25% of 25-given puzzles, so its numbers are lower bounds. Static order is the limiting factor: the extra row "+MRV" (not required by the brief) needs only 83 assignments at 30 givens. AC-3 for `!=` constraints only propagates singletons, so it is weak on its own; it matters most as a *conflict detector* (a wrong given empties a domain immediately).

## 6. Integration and the role of the NN
### Experiment 3 - NN-guided vs no correction vs random correction (30 givens, 5 seeds x 20 puzzles)
|                        | exact-recovery   | solvable     | CSP calls      |
|:-----------------------|:-----------------|:-------------|:---------------|
| ('NN-guided (UCS)', 0) | 1.0 ± 0.0        | 1.0 ± 0.0    | 1.0 ± 0.0      |
| ('NN-guided (UCS)', 1) | 0.84 ± 0.074     | 1.0 ± 0.0    | 4.4 ± 1.6      |
| ('NN-guided (UCS)', 2) | 0.69 ± 0.108     | 1.0 ± 0.0    | 18.0 ± 9.6     |
| ('NN-guided (UCS)', 3) | 0.53 ± 0.104     | 1.0 ± 0.0    | 91.2 ± 58.3    |
| ('NN-guided (UCS)', 4) | 0.0 ± 0.0        | 0.66 ± 0.096 | 1191.4 ± 269.4 |
| ('none', 0)            | 1.0 ± 0.0        | 1.0 ± 0.0    | 1.0 ± 0.0      |
| ('none', 1)            | 0.0 ± 0.0        | 0.13 ± 0.045 | 1.0 ± 0.0      |
| ('none', 2)            | 0.0 ± 0.0        | 0.01 ± 0.022 | 1.0 ± 0.0      |
| ('none', 3)            | 0.0 ± 0.0        | 0.01 ± 0.022 | 1.0 ± 0.0      |
| ('none', 4)            | 0.0 ± 0.0        | 0.01 ± 0.022 | 1.0 ± 0.0      |
| ('random', 0)          | 1.0 ± 0.0        | 1.0 ± 0.0    | 1.0 ± 0.0      |
| ('random', 1)          | 0.21 ± 0.082     | 0.9 ± 0.094  | 171.0 ± 49.0   |
| ('random', 2)          | 0.0 ± 0.0        | 0.26 ± 0.119 | 409.1 ± 47.3   |
| ('random', 3)          | 0.0 ± 0.0        | 0.18 ± 0.11  | 439.9 ± 28.0   |
| ('random', 4)          | 0.0 ± 0.0        | 0.12 ± 0.067 | 456.8 ± 27.8   |

"Random" tries up to 500 random correction sets (same maximum of 3); "none" solves the first reading as it is. NN-guided correction is far better than either: with 1 misread it recovers 0.84 of exact solutions with about 4 CSP calls, random 0.21 with 171 calls, no correction 0.00. A broken reading is almost never solvable by chance (0.13 at 1 misread, 0.01 beyond).

**False fixes.** Exact recovery drops with more misreads (0.84, 0.69, 0.53) although every puzzle is "solved": the cheapest correction set that makes the puzzle merely *solvable* is sometimes the wrong one. The uniqueness goal (optional extension, `--goal unique`) rejects those because the wrongly corrected puzzle usually has several solutions:

### Supplement - goal "solvable" vs "exactly one solution" (UCS)
|                 | exact-recovery   | solved    | expanded     |
|:----------------|:-----------------|:----------|:-------------|
| ('solvable', 1) | 0.84 ± 0.074     | 1.0 ± 0.0 | 3.4 ± 1.6    |
| ('solvable', 2) | 0.69 ± 0.108     | 1.0 ± 0.0 | 17.0 ± 9.6   |
| ('solvable', 3) | 0.53 ± 0.104     | 1.0 ± 0.0 | 90.2 ± 58.3  |
| ('unique', 1)   | 0.95 ± 0.035     | 1.0 ± 0.0 | 3.8 ± 1.9    |
| ('unique', 2)   | 0.89 ± 0.082     | 1.0 ± 0.0 | 21.2 ± 10.1  |
| ('unique', 3)   | 0.82 ± 0.125     | 1.0 ± 0.0 | 141.4 ± 62.6 |

## 7. Tests
`python -m pytest -q`: 31 tests: normal (CSP in all switch combinations, counters, known-answer search, UCS vs brute force, A\* cost equals UCS cost, generator, pipeline), edge (empty grid, complete grid, single blank, node limit, uniqueness goal, expansion limit, 25 givens) and impossible (equal givens, cell without candidate, more misreads than allowed, contradictory certain reading). Impossible cases return `no_solution` / `UNREADABLE` with a reason.

## 8. Limits
* **Controlled, not natural, errors.** Misreads are injected from the NN's own test-set mistakes, clean cells are correctly read test images, and the hard-image pools are small (7-29 images per digit), so images repeat across puzzles. Natural digit errors are about 2% per digit; real handwriting on paper (grid lines, pen types) was not tested.
* **Same writers pool for pools and mosaics:** all mosaic digits come from the MNIST test set; the NN never trained on them, but the same images are reused.
* **Undetectable errors.** A misread that leaves the puzzle solvable (but wrong) triggers nothing; with "none" about 13% of 1-misread puzzles were still solvable.
* **Search limits:** at most 3 corrections, top-3 alternatives, 3,000 expansions; a correct digit outside the NN's top-4 can never be recovered.
* **A\*** admissibility is argued, not proved to be consistent; the heuristic is weak when conflicts are not visible as duplicates.
* **CSP** timing is Python wall-clock and only meaningful relatively; Experiment 2 uses a cap, so BT numbers at 25 givens are optimistic. Logistic regression did not fully converge.
* Std is across 5 seeds (n = 5), so confidence intervals are wide.

## 9. Conclusions
Calibrated probabilities make a cheap and effective cost for correcting misreads: UCS/A\* recover most exact solutions up to 3 misreads where random correction and no correction fail. A\* keeps UCS's optimality with roughly an order of magnitude fewer expansions; Greedy is fastest but not cost-optimal. FC and AC-3 reduce CSP work substantially, and variable ordering (MRV) reduces it even more. The remaining weakness is false fixes, which the uniqueness goal reduces (0.53 -> 0.82 exact recovery at 3 misreads) at a modest extra cost.
