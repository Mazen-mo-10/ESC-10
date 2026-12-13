"""ESC-10 environmental sound recognition - Pattern Recognition course project.

Modules
-------
config      paths and audio/feature parameters
data_io     metadata loading, cleaning audit, official fold splitter
features    waveform loading and the hand-crafted feature extractor
models      the seven classifiers and K-means
evaluate    cross-validation, metrics, confusion matrices
tune        nested cross-validation for hyper-parameter tuning
explain     PCA, permutation importance, nearest-neighbour evidence
robustness  the degradation stress test (invented feature)
recommend   automatic model recommendation and the reliability score
pipeline    trains everything and saves the bundle the dashboard uses
"""
from .config import CLASSES, SR, SEED  # noqa: F401

__all__ = ["CLASSES", "SR", "SEED"]
