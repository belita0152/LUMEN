"""Class-wise decision bias chosen on the validation split.

    prediction = argmax_k (log p_k + b_k),    b_normal = 0

The bias is searched on validation probabilities only and then applied
once to the test split. Probabilities (hence AUROC / AUPRC) do not
change; only the argmax operating point moves.
"""
import numpy as np

NORMAL = 0
OBJECTIVES = ("sensitivity_macro", "f1_macro", "score_icbhi")


def biased_predictions(probs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    log_probs = np.log(np.asarray(probs, dtype=np.float64) + 1e-12)
    return (log_probs + np.asarray(bias, dtype=np.float64)).argmax(1)


def _scores(pred: np.ndarray, labels: np.ndarray, num_classes: int):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, pred), 1)
    support = confusion.sum(1)
    present = support > 0
    sensitivity = np.diag(confusion) / np.maximum(support, 1)
    precision = np.diag(confusion) / np.maximum(confusion.sum(0), 1)
    f1 = (2 * precision * sensitivity
          / np.maximum(precision + sensitivity, 1e-12))
    n_abnormal = confusion[1:].sum()
    icbhi_se = confusion[1:, 1:].trace() / n_abnormal if n_abnormal else 0.0
    return {
        "se": sensitivity,
        "sensitivity_macro": sensitivity[present].mean(),
        "f1_macro": f1[present].mean(),
        "score_icbhi": (icbhi_se + sensitivity[NORMAL]) / 2.0,
    }


def search_class_bias(probs, labels, *, classes,
                      objective="sensitivity_macro", n_se_drop=3.0,
                      grid=None, n_iter=3):
    """Coordinate search for the per-class bias.

    Args:
        probs: Validation probabilities ``[N, C]``.
        labels: Validation labels ``[N]``.
        classes: Class indices whose bias is tuned (Normal is skipped).
        objective: Validation metric to maximise, one of ``OBJECTIVES``.
        n_se_drop: Largest allowed drop of the Normal sensitivity, in
            percentage points, relative to zero bias.
        grid: Candidate bias values.
        n_iter: Maximum number of sweeps over ``classes``.

    Returns:
        ``(bias [C], info)`` where ``info`` holds the validation scores
        before (``base``) and after (``final``) the search.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    num_classes = probs.shape[1]
    if grid is None:
        grid = np.arange(-1.0, 2.0001, 0.25)
    grid = np.asarray(grid)
    bias = np.zeros(num_classes)
    base = _scores(biased_predictions(probs, bias), labels, num_classes)
    normal_se_min = base["se"][NORMAL] - n_se_drop / 100.0
    best_value = base[objective]

    for _ in range(n_iter):
        changed = False
        for class_index in classes:
            if class_index == NORMAL:
                continue
            for value in grid:
                trial = bias.copy()
                trial[class_index] = value
                scores = _scores(biased_predictions(probs, trial), labels,
                                 num_classes)
                if scores["se"][NORMAL] < normal_se_min:
                    continue
                # Ties keep the bias found first (the smaller change).
                if scores[objective] > best_value + 1e-9:
                    best_value, bias, changed = scores[objective], trial, True
        if not changed:
            break

    final = _scores(biased_predictions(probs, bias), labels, num_classes)
    return bias, {"base": base, "final": final,
                  "n_se_min": normal_se_min, "objective": objective}
