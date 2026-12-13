"""Cross-validation, metrics and confusion matrices.

All evaluation goes through the five official ESC-50 folds.  A model is
fitted on four folds and scored on the fifth, five times, so every clip is
tested exactly once and never seen during training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from .config import CLASSES

METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")


def display_value(value: float) -> float:
    """Round a metric once, so a percentage and a fraction never disagree.

    The project reports scores as "85.2 %" in charts and as "0.852" in tables.
    Rounding 0.8525 directly to three decimals gives 0.853, which contradicts
    85.2 %.  Deriving the fraction from the rounded percentage keeps every
    surface (notebook, dashboard, README, report) on the same number.
    """
    return round(float(f"{value * 100:.1f}") / 100, 3)


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def cross_validate_models(X: np.ndarray, y: np.ndarray, splitter, models: dict,
                          verbose: bool = True, collect_oof: bool = False):
    """Mean and standard deviation of every metric, per model, over the folds.

    With ``collect_oof=True`` the out-of-fold predictions of every model are
    returned as well, so the confusion matrices are drawn from exactly the
    same run instead of fitting the models a second time.
    """
    rows = []
    oof: dict[str, np.ndarray] = {}
    for name, model in models.items():
        fold_scores = []
        preds = np.empty_like(y)
        for train_idx, test_idx in splitter.split(X, y):
            m = clone(model)
            m.fit(X[train_idx], y[train_idx])
            preds[test_idx] = m.predict(X[test_idx])
            fold_scores.append(score_predictions(y[test_idx], preds[test_idx]))
        per_fold = pd.DataFrame(fold_scores)
        row = {"model": name}
        for metric in METRICS:
            row[f"{metric}_mean"] = display_value(per_fold[metric].mean())
            row[f"{metric}_std"] = display_value(per_fold[metric].std())
        rows.append(row)
        oof[name] = preds
    summary = (pd.DataFrame(rows)
               .sort_values("f1_macro_mean", ascending=False)
               .reset_index(drop=True))
    if verbose:
        for _, r in summary.iterrows():
            print(f"  {r['model']:<32s} accuracy {r['accuracy_mean']:.3f} "
                  f"+/- {r['accuracy_std']:.3f}   F1 {r['f1_macro_mean']:.3f}")
    return (summary, oof) if collect_oof else summary


def out_of_fold_predictions(X: np.ndarray, y: np.ndarray, splitter, model):
    """Every clip predicted by a model that never saw it during training."""
    y_pred = np.empty_like(y)
    for train_idx, test_idx in splitter.split(X, y):
        m = clone(model)
        m.fit(X[train_idx], y[train_idx])
        y_pred[test_idx] = m.predict(X[test_idx])
    return y_pred


def out_of_fold_probabilities(X: np.ndarray, y: np.ndarray, splitter, model):
    proba = np.zeros((len(y), len(np.unique(y))))
    for train_idx, test_idx in splitter.split(X, y):
        m = clone(model)
        m.fit(X[train_idx], y[train_idx])
        proba[test_idx] = m.predict_proba(X[test_idx])
    return proba


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray,
                     class_names: list[str] = CLASSES) -> pd.DataFrame:
    from sklearn.metrics import classification_report
    rep = classification_report(y_true, y_pred, target_names=class_names,
                               output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).T
    return df.loc[class_names + ["macro avg", "weighted avg"]].round(3)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10):
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def compare_folds(summary_a: pd.DataFrame, summary_b: pd.DataFrame,
                  name_a: str, name_b: str) -> dict:
    """Quick side-by-side of two summary tables (used for tuning before/after)."""
    a = summary_a.set_index("model").loc[name_a]
    b = summary_b.set_index("model").loc[name_b]
    return {
        "before": float(a["f1_macro_mean"]), "after": float(b["f1_macro_mean"]),
        "delta": float(b["f1_macro_mean"] - a["f1_macro_mean"]),
    }
