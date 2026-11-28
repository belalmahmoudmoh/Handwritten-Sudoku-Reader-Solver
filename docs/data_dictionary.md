# Data dictionary

All numbers below refer to MNIST (LeCun et al.), a public database; a local copy is kept in `data/raw/`
(downloaded from the GitHub mirror `fgnt/mnist`, with `ossci-datasets` and `yann.lecun.com` as fall-backs;
SHA-256 prefixes are written to `data/processed/manifest.json`). Licence: the original page gives no explicit licence; MNIST is
freely redistributed for research and teaching. Confirm before publishing the files themselves.

## `data/processed/mnist19.npz` (made by `python -m data.make_data`, seed 0)

| Array | Shape | Real / generated | Meaning |
|---|---|---|---|
| `X_train` | (45078, 28, 28) float32 | real | training images, pixels scaled to [0,1] |
| `y_train` | (45078,) int64 | real | digit-1 (0..8) |
| `X_val`, `y_val` | (8999, ...) | real | validation images (10,000 random training images, seed 0, then digit 0 removed) |
| `X_test`, `y_test` | (9020, ...) | real | the official 10,000 test images with digit 0 removed; never used for training or tuning |

Deviation from the brief: it asks for a 50,000/10,000 split. Removing digit 0 first would leave ~54k images, so
the 10,000-image validation split is taken *before* removing zeros: 45,078 train / 8,999 validation.
Training and test images come from different writers (property of MNIST).

## Generated objects (all seeded)

| Object | How it is made |
|---|---|
| Full grid | randomised backtracking (FC + MRV, random value order) from the empty grid |
| Puzzle | cells of the full grid removed in random order while the solution stays **unique** (checked by the CSP with `max_solutions=2`); stops at the requested number of givens (25/30/35); if a removal order stalls, a new order is tried (up to 40 times) |
| Mosaic | 81 cells of 28x28: a given -> a random MNIST **test** image of that digit; a blank -> all-zero image. Blank cells are recognised by the rule mean pixel < 0.01 (not by the NN) |
| Clean cell | image of the right digit that the trained NN reads correctly |
| Injected hard cell (misread) | image of the right digit that the trained NN **misreads**; images whose true digit is within the NN's top-3 are preferred (otherwise any misread; if a digit has no misread at all, its 10 least-confident images). Number of injected cells = the "misread level" (0-4), cells chosen uniformly among the givens |
| Seeds | puzzle `(seed, index, givens)`, mosaic `(seed, index, givens, misreads)`; each team should change the base seed |

Real vs generated: digit images and labels are **real**; puzzles, mosaics, the selection of clean/hard images and all
misread levels are **generated**. This is *not* photographed real-world Sudoku.
Because clean cells are guaranteed correct, the "0 misreads" level is exactly 0 errors, which makes the levels controlled.
The consequence is that error rates in the experiments are *injected*, not the natural rate of the NN (about 2% per digit).

## NN outputs used downstream
`probs[81, 9]` = temperature-scaled softmax (T fitted on validation, stored in `nn/weights.npz`); blank cells have all-zero rows.
Correction cost of cell c from read digit r to digit a: `log p(r) - log p(a)` (>= 0 because r is the arg-max).
