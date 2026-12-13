"""Deep learning on top of the course algorithms: CNNs and AST transfer learning.

This module is the appendix the team asked for.  The project itself is carried
by the classical algorithms of the course (KNN, SVM, K-means, plus the five
extra classifiers); nothing here replaces them.  What this module adds is the
modern answer to the same question on the same data:

* **Small CNN** - three convolution blocks on the 64 x 128 log-mel image of a
  clip, trained from scratch, 40 epochs.
* **Deeper CNN with augmentation** - four blocks, more channels, and random
  time shift / noise / gain / time masking on every batch, 35 epochs.
* **AST transfer learning** - the Audio Spectrogram Transformer pretrained on
  AudioSet, used frozen as a feature extractor; every clip becomes one 768
  number vector and a logistic regression is trained on those vectors.

Everything is scored on the same five official ESC-50 folds as the classical
models, and it sees the same signal: the 5 s clip loaded by
``src.features.load_audio`` (mono, 22.05 kHz, peak-normalised).  So the numbers
in ``results/deep_metrics.csv`` are directly comparable with
``results/metrics_summary.csv``.

CPU budget
----------
The whole section is written to run on one CPU core.  Two consequences are
stated openly in the notebook: the CNNs are small and trained for 40 and 35
epochs (the reference deep notebook used the same schedule), and the AST
weights stay frozen - only the logistic head on its embeddings is trained -
which is what keeps 400 forward passes affordable.  The log-mel images and the
AST embeddings are cached under ``data/processed/`` so a second run of the
notebook does not recompute them; when the cache is missing the notebook says
so and computes them.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, PROCESSED_DIR, RESULTS_DIR, SEED, SR
from .evaluate import display_value, score_predictions
from .features import load_audio

N_FRAMES = 128          # time frames of one image
N_MELS_IMAGE = 64       # mel bands of one image (the 176 hand-crafted features use 40)
MEL_CACHE = PROCESSED_DIR / "mel_images.npy"
AST_CACHE = PROCESSED_DIR / "ast_embeddings.npy"
TSNE_CSV = RESULTS_DIR / "deep_ast_tsne.csv"
HISTORY_CSV = RESULTS_DIR / "deep_history.csv"
DEEP_CSV = RESULTS_DIR / "deep_metrics.csv"
CONFUSION_NPZ = RESULTS_DIR / "deep_confusions.npz"

AST_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

# the honest caveat about the transfer-learning number, carried word for word
# into the notebook, the dashboard and the report
AST_CAVEAT = (
    "All ten ESC-10 classes are also AudioSet classes, so the AST was already "
    "trained to tell these exact sounds apart. AudioSet is built from YouTube "
    "audio and ESC-50 clips come from Freesound, which also ends up on YouTube, "
    "so a few of these clips may have been in the pretraining data. That overlap "
    "was not checked, so the transfer-learning score is an upper bound rather "
    "than a clean measure of generalisation."
)

DEEP_MODELS = ["Small CNN", "Deeper CNN + augmentation", "AST transfer (frozen)"]


# ------------------------------------------------------------ log-mel images
def log_mel_image(y: np.ndarray, sr: int = SR, n_frames: int = N_FRAMES,
                  n_mels: int = N_MELS_IMAGE) -> np.ndarray:
    """The 64 x 128 log-mel image a CNN sees for one clip.

    The same analysis as the hand-crafted features (n_fft 2048, hop 512) but with
    64 mel bands instead of 40, because a convolution can use the extra frequency
    detail. The time axis is kept instead of being averaged away, and the ~216
    frames of a 5 s clip are resampled to 128 so every image has the same width.
    """
    import librosa

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                        n_fft=2048, hop_length=512)
    mel = librosa.power_to_db(mel, ref=np.max)
    idx = np.linspace(0, mel.shape[1] - 1, n_frames).astype(int)
    return mel[:, idx].astype(np.float32)


def build_mel_images(df: pd.DataFrame, cache_path: Path = MEL_CACHE,
                     force: bool = False, verbose: bool = True) -> np.ndarray:
    """(n, 1, 64, 128) float32 tensor-ready images, each scaled on its own."""
    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        images = np.load(cache_path)
        if images.shape[0] == len(df):
            if verbose:
                print(f"loaded the {images.shape[0]} log-mel images cached by an earlier run of this "
                      f"notebook ({cache_path.name}); delete it to recompute")
            return images

    t0 = time.time()
    images = np.empty((len(df), 1, N_MELS_IMAGE, N_FRAMES), dtype=np.float32)
    for i, path in enumerate(df["path"]):
        y, sr = load_audio(path)
        images[i, 0] = log_mel_image(y, sr)
    images = standardise_images(images)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, images)
    if verbose:
        print(f"computed {len(images)} log-mel images in {time.time() - t0:.0f} s "
              f"and cached them in {cache_path.name}")
    return images


def standardise_images(images: np.ndarray) -> np.ndarray:
    """Scale every image on its own: mean 0, std 1 inside that clip."""
    mean = images.mean(axis=(2, 3), keepdims=True)
    std = images.std(axis=(2, 3), keepdims=True)
    return ((images - mean) / (std + 1e-5)).astype(np.float32)


# ----------------------------------------------------------------- the models
def small_cnn(n_classes: int = len(CLASSES)):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, n_classes))


def deeper_cnn(n_classes: int = len(CLASSES)):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
        nn.Linear(128, n_classes))


def augment_batch(x):
    """Four random changes, different every epoch, for the deeper CNN."""
    import torch

    x = torch.roll(x, int(torch.randint(-20, 21, (1,))), dims=-1)   # move in time
    x = x + 0.1 * torch.randn_like(x)                               # background noise
    x = x * (1 + 0.2 * torch.randn(x.shape[0], 1, 1, 1))            # louder or quieter
    keep = (torch.rand(x.shape[0], 1, 1, x.shape[-1]) > 0.15).float()
    return x * keep                                                 # hide some time frames


# ------------------------------------------------------------------ training
def _train_epochs(model, xt, yt, epochs, bs=32, augment=None, verbose=False,
                  label=""):
    import torch
    import torch.nn as nn

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"loss": [], "acc": []}
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(xt))
        running = 0.0
        for i in range(0, len(xt), bs):
            idx = order[i:i + bs]
            xb, yb = xt[idx], yt[idx]
            if augment is not None:
                xb = augment(xb)
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        hist["loss"].append(running / len(xt))
        model.eval()
        with torch.no_grad():
            correct = (model(xt).argmax(1) == yt).float().mean().item()
        hist["acc"].append(correct)
        sched.step()
        if verbose and (ep + 1) % 10 == 0:
            print(f"    {label} epoch {ep + 1}/{epochs}: loss {hist['loss'][-1]:.3f} "
                  f"train accuracy {hist['acc'][-1]:.3f}")
    return hist


def run_cnn_cv(build_model, images: np.ndarray, y: np.ndarray, folds: np.ndarray,
               epochs: int, augment=None, verbose: bool = True, label="CNN"):
    """Five official folds, one CNN trained from scratch per fold."""
    import torch

    torch.set_num_threads(1)
    xt = torch.from_numpy(np.ascontiguousarray(images)).float()
    yt = torch.from_numpy(np.asarray(y)).long()
    accs, preds, history = [], np.zeros(len(y), dtype=int), None
    for f in sorted(np.unique(folds)):
        train_idx = np.flatnonzero(folds != f)
        test_idx = np.flatnonzero(folds == f)
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"fold {f} leaves an empty side; check the fold column")
        torch.manual_seed(SEED + int(f))
        model = build_model()
        hist = _train_epochs(model, xt[train_idx], yt[train_idx], epochs,
                             augment=augment, verbose=verbose, label=label)
        model.eval()
        with torch.no_grad():
            preds[test_idx] = model(xt[test_idx]).argmax(1).numpy()
        acc = float((preds[test_idx] == np.asarray(y)[test_idx]).mean())
        accs.append(acc)
        if history is None:
            history = hist
        if verbose:
            print(f"  fold {int(f)}: accuracy {acc:.3f}")
    return np.array(accs), preds, history


# ------------------------------------------------------- AST transfer learning
def ast_embeddings(df: pd.DataFrame, cache_path: Path = AST_CACHE,
                   force: bool = False, batch_size: int = 4,
                   verbose: bool = True) -> np.ndarray:
    """One 768 number vector per clip from the frozen AudioSet transformer."""
    import gc

    import librosa
    import torch
    import transformers
    from transformers import ASTModel, AutoFeatureExtractor

    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        feats = np.load(cache_path)
        if feats.shape[0] == len(df):
            if verbose:
                print(f"loaded the {feats.shape[0]} AST embeddings cached by an earlier run of this "
                      f"notebook ({cache_path.name}); delete it to recompute")
            return feats

    transformers.logging.set_verbosity_error()
    gc.collect()
    extractor = AutoFeatureExtractor.from_pretrained(AST_NAME)
    model = ASTModel.from_pretrained(AST_NAME).eval()

    waves = []
    for path in df["path"]:
        y, sr = load_audio(path)
        waves.append(librosa.resample(y, orig_sr=sr, target_sr=16_000))  # AST wants 16 kHz

    feats = []
    t0 = time.time()
    for i in range(0, len(waves), batch_size):
        inputs = extractor(waves[i:i + batch_size], sampling_rate=16_000,
                           return_tensors="pt")
        with torch.no_grad():
            hidden = model(**inputs).last_hidden_state[:, 2:, :]   # drop the 2 special tokens
        feats.append(hidden.mean(1).numpy())                      # average over time
        if verbose and (i // batch_size + 1) % 20 == 0:
            done = i + batch_size
            print(f"  {min(done, len(waves))}/{len(waves)} clips, {time.time() - t0:.0f} s")
    embeddings = np.concatenate(feats).astype(np.float32)
    np.save(cache_path, embeddings)
    del model
    gc.collect()
    if verbose:
        print(f"computed {embeddings.shape} AST embeddings in {time.time() - t0:.0f} s "
              f"and cached them in {cache_path.name}")
    return embeddings


# ------------------------------------------------------------- the comparison
def deep_summary(rows: list[dict]) -> pd.DataFrame:
    """One row per deep model, every score rounded by evaluate.display_value."""
    table = pd.DataFrame(rows)
    for col in ("accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std"):
        table[col] = table[col].apply(display_value)
    return table.sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)


def fold_scores(y: np.ndarray, preds: np.ndarray, folds: np.ndarray):
    """Per-fold accuracy and macro F1, so the deep models report the same metrics."""
    accs, f1s = [], []
    for f in sorted(np.unique(folds)):
        mask = folds == f
        s = score_predictions(np.asarray(y)[mask], preds[mask])
        accs.append(s["accuracy"])
        f1s.append(s["f1_macro"])
    return np.array(accs), np.array(f1s)


def save_deep_results(table: pd.DataFrame, confusions: dict, per_class: dict,
                      tsne: np.ndarray | None = None, histories: dict | None = None) -> None:
    """Write every deep result the dashboard and the report read."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(DEEP_CSV, index=False)
    np.savez(CONFUSION_NPZ, **{k.replace(" ", "_"): v for k, v in confusions.items()})
    if per_class:
        for name, df in per_class.items():
            df.to_csv(RESULTS_DIR / f"deep_per_class_{name.replace(' ', '_')}.csv")
    if histories:
        rows = []
        for name, hist in histories.items():
            for epoch, (loss, acc) in enumerate(zip(hist["loss"], hist["acc"]), start=1):
                rows.append({"model": name, "epoch": epoch, "loss": loss, "train_accuracy": acc})
        pd.DataFrame(rows).to_csv(HISTORY_CSV, index=False)
    if tsne is not None:
        pd.DataFrame({"x": tsne[:, 0], "y": tsne[:, 1],
                      "class": [CLASSES[i] for i in tsne[:, 2].astype(int)]}).to_csv(
            TSNE_CSV, index=False)


def load_deep_results():
    """What the dashboard reads: the table, the confusion matrices, the curves, the t-SNE."""
    if not DEEP_CSV.is_file():
        return None
    table = pd.read_csv(DEEP_CSV)
    confusions = {}
    if CONFUSION_NPZ.is_file():
        with np.load(CONFUSION_NPZ) as z:
            confusions = {k.replace("_", " "): z[k] for k in z.files}
    per_class = {}
    for path in sorted(RESULTS_DIR.glob("deep_per_class_*.csv")):
        name = path.stem.replace("deep_per_class_", "").replace("_", " ")
        per_class[name] = pd.read_csv(path, index_col=0)
    tsne = pd.read_csv(TSNE_CSV) if TSNE_CSV.is_file() else None
    history = pd.read_csv(HISTORY_CSV) if HISTORY_CSV.is_file() else None
    return {"table": table, "confusions": confusions, "per_class": per_class,
            "tsne": tsne, "history": history, "caveat": AST_CAVEAT, "models": DEEP_MODELS}
