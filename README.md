# P7 - Handwritten Sudoku Reader and Solver (NN + Search + CSP)

A neural network reads a Sudoku written in handwritten MNIST digits; when a misread digit makes the puzzle
unsolvable, **search** looks for the cheapest set of digit corrections (cost = NN probability loss) and the
**CSP** (Backtracking, Forward Checking, AC-3 - separately switchable) tests each corrected puzzle and solves it.

```
mosaic -> NN (probabilities) -> AC-3 finds conflict -> Search proposes corrections -> CSP tests/solves -> solution
                                                              ^------ unsolvable: next cheapest set ------|
```

## Layout
| Folder | Content |
|---|---|
| `data/` | `make_data.py` (download + preprocess, seed 0), `puzzles.py` (seeded puzzle + mosaic generator) |
| `nn/` | `model.py` (NumPy MLP, Adam, temperature scaling, ECE), `train.py` (+ logistic-regression baseline), `weights.npz` |
| `csp/` | `sudoku_csp.py` (BT / FC / AC-3 switches, MRV option, counters) |
| `search/` | `correction_search.py` (UCS, Greedy, A*, random baseline, counters) |
| `integration/` | `reader.py`, `pipeline.py` |
| `eval/` | `experiments.py` (the three experiments) |
| `tests/` | 31 pytest cases (normal / edge / impossible) |
| `docs/` | `data_dictionary.md`, `report.md` |
| `results/` | tables (`exp*_table.md/csv`), plots (`*.png`), raw per-run CSVs |

## Setup (Python 3.12)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run (exact commands, from the project root)
```bash
python -m data.make_data            # download MNIST (~11 MB) + preprocess, seed 0
python -m nn.train                  # ~1 min on CPU; writes nn/weights.npz, results/nn_*.png/json
python run_demo.py                  # integrated demo -> results/demo.png
python -m pytest -q                 # 31 tests
python -m eval.experiments          # 5 seeds x 20 puzzles per setting, ~10-15 min on 1 CPU
```

### Demo options (for the live demo)
```bash
python run_demo.py --seed 4 --misreads 2 --trace            # search trace
python run_demo.py --correction none                        # NN-guided correction OFF
python run_demo.py --correction random                      # random correction instead of NN
python run_demo.py --algo astar | greedy | ucs              # compare searches
python run_demo.py --goal unique                            # require exactly one solution
python run_demo.py --seed 4 --misreads 4                    # beyond the 3-correction limit -> "UNREADABLE"
```
The demo prints the CSP counters for BT, BT+FC and BT+FC+AC-3 on the final puzzle (panel F of the figure).

## Reproducibility notes
Every random choice is seeded (data split, NN init, puzzles, image sampling, random baseline). Experiments
re-generate puzzles per seed (seeds 0-4); tables show mean +/- sample std (ddof=1) *across seeds*, each seed
being the mean over 20 puzzles.

## Not included
The 10-minute presentation, the live-demo delivery and the individual contribution statements / git log must be
produced by the team (`git init && git add . && git commit` gives the log).
