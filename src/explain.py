"""Explainable output: PCA, permutation feature importance, nearest evidence.

These functions answer the question a TA will ask: *why* did the model say
"dog"?  Two answers are provided.

1. Globally, which features carry the decision (permutation importance and
   feature selection scores).
2. Locally, which training clips the query clip is most similar to.  For a
   KNN that is literally the decision; for any other model it shows the
   acoustic evidence that supports or contradicts the answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler


def pca_projection(X: np.ndarray, n_components: int = 2, seed: int = 0):
    """Standardise, then project to `n_components` principal components."""
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=n_components, random_state=seed)
    return pca.fit_transform(Xs), pca


def permutation_importance_table(model, X_test: np.ndarray, y_test: np.ndarray,
                                 feature_names: list[str], n_repeats: int = 8,
                                 seed: int = 0) -> pd.DataFrame:
    """How much accuracy is lost when one feature is shuffled."""
    res = permutation_importance(model, X_test, y_test, scoring="accuracy",
                                 n_repeats=n_repeats, random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": feature_names,
                          "importance_mean": res.importances_mean,
                          "importance_std": res.importances_std})
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True))


def nearest_neighbours(X_train_scaled: np.ndarray, y_train: np.ndarray,
                       filenames: list[str], class_names: list[str],
                       x_query_scaled: np.ndarray, k: int = 3) -> pd.DataFrame:
    """The k most similar training clips to one query, by Euclidean distance."""
    x = np.asarray(x_query_scaled, dtype=float).ravel()
    distances = np.linalg.norm(X_train_scaled - x, axis=1)
    order = np.argsort(distances)[:k]
    return pd.DataFrame({
        "rank": np.arange(1, k + 1),
        "filename": [filenames[i] for i in order],
        "label": [class_names[y_train[i]] for i in order],
        "distance": distances[order].round(3),
    })


def neighbour_agreement(nn: pd.DataFrame, predicted_label: str) -> float:
    """Distance-weighted share of the nearest clips that carry the predicted label.

    The closest clip counts more than the fifth one, which matters because a
    single very close match is strong evidence on its own.
    """
    w = 1.0 / (nn["distance"].to_numpy(dtype=float) + 1e-6)
    match = (nn["label"].to_numpy() == predicted_label).astype(float)
    return float((w * match).sum() / w.sum())


def novelty_threshold(X_train_scaled: np.ndarray) -> float:
    """Typical distance between a training clip and its nearest other clip.

    The 95th percentile of those nearest-neighbour distances is used as the
    "as far as the training data itself reaches" reference.
    """
    X = np.asarray(X_train_scaled, dtype=float)
    step = max(1, len(X) // 120)
    idx = np.arange(0, len(X), step)
    d = np.linalg.norm(X[idx][:, None, :] - X[None, :, :], axis=2)
    d[np.arange(len(idx)), idx] = np.inf          # ignore the distance to itself
    return float(np.percentile(d.min(axis=1), 95))


def novelty_score(X_train_scaled: np.ndarray, x_query_scaled: np.ndarray,
                  threshold: float | None = None) -> float:
    """0 = as typical as the training data, 1 = far outside it."""
    X = np.asarray(X_train_scaled, dtype=float)
    x = np.asarray(x_query_scaled, dtype=float).ravel()
    if threshold is None:
        threshold = novelty_threshold(X)
    d_query = float(np.min(np.linalg.norm(X - x, axis=1)))
    return float(np.clip(d_query / max(threshold, 1e-9), 0.0, 1.0))


def select_features(X: np.ndarray, y: np.ndarray, feature_names: list[str],
                    k: int = 40) -> tuple[list[str], pd.DataFrame]:
    """Univariate feature selection with mutual information (bonus item)."""
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    sel = SelectKBest(mutual_info_classif, k=min(k, X.shape[1]))
    sel.fit(X, y)
    scores = pd.DataFrame({"feature": feature_names, "mi_score": sel.scores_})
    scores = scores.sort_values("mi_score", ascending=False).reset_index(drop=True)
    return [feature_names[i] for i in np.argsort(sel.scores_)[::-1][:k]], scores
