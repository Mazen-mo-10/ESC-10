"""Hyper-parameter tuning with *nested* cross-validation.

If the grid search runs on the same folds that are used to report the score,
the reported number is optimistic: the parameters were chosen while looking
at the test fold.  Nested CV avoids that.  For each outer fold we run the
grid search on the four training folds only (inner 3-fold CV), then score
the selected model once on the held-out fold.  The mean of those five outer
scores is an honest estimate of the tuned model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import SEED
from .evaluate import display_value, score_predictions


def tuning_grids() -> dict:
    """Search spaces for the two course algorithms (kept small and explainable)."""
    from .models import _pipe
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    return {
        "K-Nearest Neighbours": (
            _pipe(KNeighborsClassifier()),
            {
                "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
        ),
        "Support Vector Machine": (
            _pipe(SVC(probability=False, random_state=SEED)),
            {
                "clf__C": [0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.001, 0.01],
                "clf__kernel": ["rbf"],
            },
        ),
    }


def nested_cv(estimator, param_grid: dict, X: np.ndarray, y: np.ndarray,
              outer_splitter, inner_folds: int = 3, verbose: bool = True) -> dict:
    """Grid search inside every training fold; score once on the outer test fold."""
    outer_scores, chosen = [], []
    for i, (train_idx, test_idx) in enumerate(outer_splitter.split(X, y), start=1):
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=SEED)
        gs = GridSearchCV(clone(estimator), param_grid, cv=inner,
                          scoring="f1_macro", n_jobs=1, refit=True)
        gs.fit(X[train_idx], y[train_idx])
        scores = score_predictions(y[test_idx], gs.predict(X[test_idx]))
        outer_scores.append(scores)
        chosen.append(gs.best_params_)
        if verbose:
            print(f"  outer fold {i}: best={gs.best_params_}  "
                  f"test F1={display_value(scores['f1_macro']):.3f}")
    per_fold = pd.DataFrame(outer_scores)
    result = {
        "fold_scores": per_fold,
        "mean": {k: display_value(v) for k, v in per_fold.mean().to_dict().items()},
        "std": {k: display_value(v) for k, v in per_fold.std().to_dict().items()},
        "chosen_params": chosen,
    }
    if verbose:
        print(f"  nested-CV mean F1 = {result['mean']['f1_macro']:.3f} "
              f"+/- {result['std']['f1_macro']:.3f}")
    return result


def summarise_nested(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        rows.append({
            "model": name,
            "accuracy_mean": res["mean"]["accuracy"],
            "accuracy_std": res["std"]["accuracy"],
            "f1_macro_mean": res["mean"]["f1_macro"],
            "f1_macro_std": res["std"]["f1_macro"],
            "most_common_params": str(res["chosen_params"][0]),
        })
    return pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False)
