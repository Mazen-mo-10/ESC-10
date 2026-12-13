"""Train every model, evaluate it, and save one bundle the dashboard loads.

Run it with::

    python -m src.pipeline

Outputs
-------
results/metrics_summary.csv      cross-validated scores of the seven models
results/tuning_summary.csv       nested-CV scores after tuning
results/cluster_quality.json     K-means quality (ARI / NMI / purity)
artifacts/esc10_bundle.joblib    models + scaler + PCA + K-means + training data
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import (ARTIFACT_DIR, CLASSES, FEATURES_CSV, RESULTS_DIR, SEED)
from .data_io import clean_dataset, fold_splitter, load_metadata
from .evaluate import confusion, cross_validate_models, per_class_report
from .explain import pca_projection
from .features import build_feature_table, feature_columns, split_xy
from .models import (classifier_zoo, cluster_features, cluster_quality,
                     cluster_vs_class)
from .recommend import recommend_model
from .tune import nested_cv, summarise_nested, tuning_grids


def train_all(force_features: bool = False, verbose: bool = True) -> dict:
    meta = load_metadata()
    df, _report = clean_dataset(meta, verbose=verbose)
    table = build_feature_table(df, force=force_features, verbose=verbose)
    X, y = split_xy(table)
    cols = feature_columns(table)
    splitter = fold_splitter(table)

    if verbose:
        print(f"feature matrix: {X.shape[0]} clips x {X.shape[1]} features")

    zoo = classifier_zoo()
    summary, oof = cross_validate_models(X, y, splitter, zoo, verbose=verbose,
                                         collect_oof=True)
    summary.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    confusions = {name: confusion(y, preds) for name, preds in oof.items()}
    per_class = {name: per_class_report(y, preds, CLASSES) for name, preds in oof.items()}
    per_class[recommend_model(summary)["model"]].to_csv(
        RESULTS_DIR / "per_class_report_best_model.csv")

    if verbose:
        print("tuning KNN and SVM with nested cross-validation ...")
    nested = {}
    for name, (est, grid) in tuning_grids().items():
        nested[name] = nested_cv(est, grid, X, y, splitter, verbose=verbose)
    tuned = summarise_nested(nested)
    tuned.to_csv(RESULTS_DIR / "tuning_summary.csv", index=False)

    recommendation = recommend_model(summary)
    if verbose:
        print("recommended model:", recommendation["reason"])

    # --- fit everything on the full dataset for the dashboard -------------
    fitted = {}
    for name, model in classifier_zoo().items():
        model.fit(X, y)
        fitted[name] = model

    # shared scaled space used for neighbours, novelty and the PCA picture
    shared_scaler = StandardScaler().fit(X)
    X_scaled = shared_scaler.transform(X)
    proj, pca = pca_projection(X)

    k = len(CLASSES)
    labels, kmeans = cluster_features(X, k=k)
    quality = cluster_quality(y, labels)
    cluster_vs_class(y, labels, CLASSES).to_csv(RESULTS_DIR / "cluster_vs_class.csv")

    bundle = {
        "models": fitted,
        "metrics": summary,
        "oof_predictions": oof,
        "confusions": confusions,
        "per_class": per_class,
        "tuning": tuned,
        "recommended_model": recommendation["model"],
        "recommendation_reason": recommendation["reason"],
        "classes": CLASSES,
        "feature_columns": cols,
        "scaler": shared_scaler,
        "X_train": X.astype(np.float32),
        "X_train_scaled": X_scaled.astype(np.float32),
        "y_train": y,
        "filenames": table["filename"].tolist(),
        "pca": pca,
        "pca_projection": proj.astype(np.float32),
        "kmeans": kmeans,
        "cluster_labels": labels,
        "cluster_quality": quality,
        "fold_ids": table["fold"].to_numpy(),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_DIR / "esc10_bundle.joblib", compress=3)
    (RESULTS_DIR / "cluster_quality.json").write_text(json.dumps(quality, indent=2))
    if verbose:
        print("saved", ARTIFACT_DIR / "esc10_bundle.joblib")
        print("cluster quality:", {k: round(v, 3) for k, v in quality.items()})
    return bundle


if __name__ == "__main__":
    train_all(force_features=False)
