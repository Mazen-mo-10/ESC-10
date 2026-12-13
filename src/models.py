"""The classifiers and the clustering algorithms used in the project.

Every classifier is wrapped in a scikit-learn ``Pipeline`` whose first step
is a ``StandardScaler``.  That detail matters: the scaler is fitted inside
each training fold only, so the test fold never influences the scaling and
no information leaks from test to train.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED


def _pipe(clf) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def classifier_zoo(random_state: int = SEED) -> dict[str, Pipeline]:
    """The seven classifiers compared in the project.

    KNN and SVM are the two required by the course; the other five are the
    "extra algorithms" of the bonus list.
    """
    return {
        "K-Nearest Neighbours (k=5)": _pipe(KNeighborsClassifier(n_neighbors=5)),
        "Support Vector Machine (RBF)": _pipe(
            SVC(C=10, gamma="scale", probability=True, random_state=random_state)
        ),
        "Logistic Regression": _pipe(
            LogisticRegression(max_iter=3000, C=1.0, random_state=random_state)
        ),
        "Decision Tree": _pipe(DecisionTreeClassifier(random_state=random_state)),
        "Random Forest (300 trees)": _pipe(
            RandomForestClassifier(n_estimators=300, random_state=random_state,
                                   n_jobs=1)
        ),
        "Gaussian Naive Bayes": _pipe(GaussianNB()),
        "Multi-Layer Perceptron": _pipe(
            MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=800,
                          early_stopping=False, random_state=random_state)
        ),
    }


# ------------------------------------------------------------- clustering
def cluster_features(X: np.ndarray, k: int = 10, random_state: int = SEED):
    """K-means on standardised features; returns (labels, fitted pipeline)."""
    km = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=random_state)),
    ])
    labels = km.fit_predict(X)
    return labels, km


def cluster_diagnostics(X: np.ndarray, k_range=range(2, 13),
                        random_state: int = SEED) -> pd.DataFrame:
    """Inertia and silhouette score for a range of k (elbow + silhouette)."""
    rows = []
    for k in k_range:
        km = Pipeline([
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=random_state)),
        ])
        labels = km.fit_predict(X)
        Xs = StandardScaler().fit_transform(X)
        rows.append({
            "k": k,
            "inertia": float(km.named_steps["kmeans"].inertia_),
            "silhouette": float(silhouette_score(Xs, labels, sample_size=min(400, len(X)),
                                                 random_state=random_state)),
        })
    return pd.DataFrame(rows)


def purity_score(y_true: np.ndarray, labels: np.ndarray) -> float:
    """Cluster purity: each cluster is assigned its majority class."""
    total = 0
    for c in np.unique(labels):
        members = y_true[labels == c]
        if len(members):
            total += np.bincount(members).max()
    return total / len(y_true)


def cluster_quality(y_true: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "adjusted_rand_index": float(adjusted_rand_score(y_true, labels)),
        "normalised_mutual_info": float(normalized_mutual_info_score(y_true, labels)),
        "purity": float(purity_score(y_true, labels)),
    }


def cluster_vs_class(y_true: np.ndarray, labels: np.ndarray,
                     class_names: list[str]) -> pd.DataFrame:
    """Contingency table of clusters (rows) against true classes (columns)."""
    table = pd.crosstab(pd.Series(labels, name="cluster"),
                        pd.Series([class_names[i] for i in y_true], name="class"))
    return table
