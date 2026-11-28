"""NN reading of a 9x9 mosaic: blank rule + calibrated digit probabilities."""
import numpy as np
from data.puzzles import is_blank


def read_mosaic(model, cells):
    """cells: (81,28,28).  Returns (read_grid list[81], probs ndarray(81,9)); blank -> 0 / zeros."""
    blank = np.array([is_blank(c) for c in cells])
    probs = np.zeros((81, 9), np.float64)
    if (~blank).any():
        probs[~blank] = model.predict_proba(cells[~blank])
    grid = [0 if blank[c] else int(probs[c].argmax()) + 1 for c in range(81)]
    return grid, probs
