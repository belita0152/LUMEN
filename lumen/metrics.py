"""Segment-level classification metrics and report tables.

Besides the usual macro metrics this module reports the ICBHI 2017
challenge scores, which are defined differently:

    ICBHI Se    = recall pooled over all abnormal classes
    ICBHI Sp    = recall of the Normal class
    ICBHI Score = (ICBHI Se + ICBHI Sp) / 2

``(macro Se + macro Sp) / 2`` is *not* the ICBHI score: one-vs-rest
specificity of a rare class is close to 100 % by construction.
"""
import csv
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np


def _trapezoid(y, x) -> float:
    integrate = getattr(np, "trapezoid", None) or np.trapz  # numpy >= 2.0
    return float(integrate(y, x))


def _roc_auc_binary(y_true: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (trapezoidal rule)."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    # A stable sort keeps the result deterministic with tied scores.
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    n_pos, n_neg = tp[-1], fp[-1]
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return _trapezoid(np.concatenate([[0.0], tp / n_pos, [1.0]]),
                      np.concatenate([[0.0], fp / n_neg, [1.0]]))


def _pr_auc_binary(y_true: np.ndarray, score: np.ndarray) -> float:
    """Average precision: ``sum_n (R_n - R_{n-1}) * P_n`` (step sum)."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    n_pos = tp[-1]
    if n_pos == 0:
        return float("nan")
    recall = tp / n_pos
    precision = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(np.diff(np.concatenate([[0.0], recall]))
                        * precision))


def curve_metrics(probs: np.ndarray, targets: np.ndarray, num_classes: int,
                  normal_class: int = 0) -> Dict[str, object]:
    """One-vs-rest AUROC / AUPRC from per-sample probabilities.

    ``auroc_abnormal`` is the binary abnormal-vs-normal AUROC with
    ``1 - p(normal)`` as the score.
    """
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets).astype(np.int64).ravel()
    if probs.ndim != 2 or probs.shape[1] != num_classes:
        raise ValueError(
            f"probs must be [N, {num_classes}], got {probs.shape}")
    if probs.shape[0] != targets.shape[0]:
        raise ValueError(
            f"probs ({probs.shape[0]}) and targets ({targets.shape[0]}) "
            "differ in length")
    support = np.array([(targets == c).sum() for c in range(num_classes)],
                       dtype=np.int64)
    auroc = np.full(num_classes, np.nan)
    auprc = np.full(num_classes, np.nan)
    for c in range(num_classes):
        is_class = (targets == c).astype(np.int64)
        auroc[c] = _roc_auc_binary(is_class, probs[:, c])
        auprc[c] = _pr_auc_binary(is_class, probs[:, c])
    auroc_abnormal = float("nan")
    if 0 <= normal_class < num_classes:
        auroc_abnormal = _roc_auc_binary(
            (targets != normal_class).astype(np.int64),
            1.0 - probs[:, normal_class])
    return {
        "per_class_auroc": auroc.tolist(),
        "per_class_auprc": auprc.tolist(),
        "auroc_macro": (float(np.nanmean(auroc))
                        if np.isfinite(auroc).any() else 0.0),
        "auprc_macro": (float(np.nanmean(auprc))
                        if np.isfinite(auprc).any() else 0.0),
        "prevalence": (support / max(len(targets), 1)).tolist(),
        "auroc_abnormal": auroc_abnormal,
    }


def classification_metrics(preds: np.ndarray, targets: np.ndarray,
                           num_classes: int, normal_class: int = 0,
                           probs: Optional[np.ndarray] = None,
                           epsilon: float = 1e-6) -> Dict[str, object]:
    """Confusion-matrix metrics, plus AUROC / AUPRC when ``probs`` is given.

    Per-class specificity is reported under two definitions:

    * ``per_class_specificity``: one-vs-rest (negatives = every other
      class),
    * ``per_class_specificity_icbhi``: negatives = Normal segments only.

    Classes that do not occur in ``targets`` are left out of the macro
    averages.
    """
    preds = np.asarray(preds).astype(np.int32)
    targets = np.asarray(targets).astype(np.int32)
    confusion = np.bincount(
        num_classes * targets + preds, minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes).astype(np.float64)
    total = confusion.sum()
    tp = np.diag(confusion)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    tn = total - tp - fp - fn
    support = confusion.sum(axis=1)

    sensitivity = tp / (tp + fn + epsilon)
    specificity = tn / (tn + fp + epsilon)
    precision = tp / (tp + fp + epsilon)
    f1 = 2 * precision * sensitivity / (precision + sensitivity + epsilon)

    n_normal = support[normal_class]
    specificity_icbhi = np.array([
        (n_normal - confusion[normal_class, c]) / (n_normal + epsilon)
        for c in range(num_classes)])
    specificity_icbhi[normal_class] = tp[normal_class] / (n_normal + epsilon)

    present = support > 0

    def macro(values):
        return float(values[present].mean()) if present.any() else 0.0

    abnormal = [c for c in range(num_classes) if c != normal_class]
    n_abnormal = support[abnormal].sum()
    se_icbhi = tp[abnormal].sum() / (n_abnormal + epsilon)
    sp_icbhi = tp[normal_class] / (n_normal + epsilon)
    # Abnormal segments that were not sent to Normal (detected), and the
    # share of those assigned to the right abnormal class (subtype).
    detected = n_abnormal - confusion[abnormal, normal_class].sum()

    result = {
        "accuracy": float(tp.sum() / (total + epsilon)),
        "f1_macro": macro(f1),
        "f1_weighted": float((f1 * support / (support.sum() + epsilon)).sum()),
        "sensitivity_macro": macro(sensitivity),
        "specificity_macro": macro(specificity),
        "precision_macro": macro(precision),
        "per_class_sensitivity": sensitivity.tolist(),
        "per_class_specificity": specificity.tolist(),
        "per_class_specificity_icbhi": specificity_icbhi.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_f1": f1.tolist(),
        "support": support.astype(int).tolist(),
        "confusion_matrix": confusion.astype(int).tolist(),
        "se_icbhi": float(se_icbhi),
        "sp_icbhi": float(sp_icbhi),
        "score_icbhi": float((se_icbhi + sp_icbhi) / 2),
        "detection_rate": float(detected / (n_abnormal + epsilon)),
        "subtype_rate": float(tp[abnormal].sum() / (detected + epsilon)),
    }
    if probs is not None:
        result.update(curve_metrics(probs, targets, num_classes,
                                    normal_class=normal_class))
    return result


def _class_labels(result: Dict, class_names: Optional[Sequence]) -> list:
    n = len(result["support"])
    names = [str(name) for name in (class_names or [])][:n]
    return names + [f"c{index}" for index in range(len(names), n)]


def print_final_table(result: Dict, class_names: Sequence,
                      model_name: str = "Model") -> None:
    """Print the overall / per-class table and the confusion matrix."""
    names = _class_labels(result, class_names)
    n = len(names)
    auroc = result.get("per_class_auroc", [None] * n)
    auprc = result.get("per_class_auprc", [None] * n)

    def score(value):
        if value is None or value != value:
            return f"{'-':>8}"
        return f"{value:>8.3f}"

    def percent(value, width=8):
        if value is None or value != value:
            return f"{'-':>{width}}"
        return f"{value * 100:>{width}.2f}"

    header = (f"{'':<22}{'AUROC':>8}{'AUPRC':>8}{'MF1':>8}{'Se':>8}{'Sp':>8}"
              f"{'ICBHI Se':>10}{'ICBHI Sp':>10}{'ICBHI Score':>13}")
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    print(f"{model_name[:21]:<22}"
          + score(result.get("auroc_macro"))
          + score(result.get("auprc_macro"))
          + percent(result["f1_macro"])
          + percent(result["sensitivity_macro"])
          + percent(result["specificity_macro"])
          + percent(result["se_icbhi"], 10)
          + percent(result["sp_icbhi"], 10)
          + percent(result["score_icbhi"], 13))
    for index in range(n):
        label = f"{names[index][0].upper()} (n={result['support'][index]})"
        print(f"{label:<22}"
              + score(auroc[index]) + score(auprc[index])
              + percent(result["per_class_f1"][index])
              + percent(result["per_class_sensitivity"][index])
              + percent(result["per_class_specificity_icbhi"][index])
              + f"{'-':>10}{'-':>10}{'-':>13}")
    print("-" * len(header))
    print("  Class rows: Sp uses Normal segments as the only negatives. "
          "Overall row: macro one-vs-rest Sp.")
    print("  ICBHI Sp = Normal recall, ICBHI Se = pooled recall of the "
          "abnormal classes.")

    print("\nconfusion matrix (row = true, column = predicted)")
    print(f"{'':<22}" + "".join(f"{name[0].upper():>8}" for name in names))
    for index, row in enumerate(result["confusion_matrix"]):
        label = f"{names[index][0].upper()} (n={result['support'][index]})"
        print(f"{label:<22}" + "".join(f"{value:>8d}" for value in row))
    print("=" * len(header))


def metrics_to_csv(result: Dict, path,
                   class_names: Optional[Sequence] = None) -> str:
    """Write the overall and per-class metrics as a paper-ready CSV."""
    names = _class_labels(result, class_names)
    n = len(names)
    auroc = result.get("per_class_auroc", [None] * n)
    auprc = result.get("per_class_auprc", [None] * n)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def text(value, fmt="{:.3f}"):
        return "" if value is None or value != value else fmt.format(value)

    def percent(value):
        return text(value * 100, "{:.2f}")

    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "n", "AUROC", "AUPRC", "ACC", "MF1", "Se",
                         "Sp_ICBHI", "Sp_ovr", "Prec", "F1",
                         "ICBHI_Se", "ICBHI_Sp", "ICBHI_Score"])
        writer.writerow([
            "Overall", sum(result["support"]),
            text(result.get("auroc_macro")), text(result.get("auprc_macro")),
            percent(result["accuracy"]), percent(result["f1_macro"]),
            percent(result["sensitivity_macro"]), "",
            percent(result["specificity_macro"]), "", "",
            percent(result["se_icbhi"]), percent(result["sp_icbhi"]),
            percent(result["score_icbhi"])])
        for index in range(n):
            writer.writerow([
                names[index], result["support"][index],
                text(auroc[index]), text(auprc[index]), "", "",
                percent(result["per_class_sensitivity"][index]),
                percent(result["per_class_specificity_icbhi"][index]),
                percent(result["per_class_specificity"][index]),
                percent(result["per_class_precision"][index]),
                percent(result["per_class_f1"][index]), "", "", ""])
    return str(path)
