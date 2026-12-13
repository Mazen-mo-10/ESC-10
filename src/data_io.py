"""Dataset loading, quality checks and the official cross-validation splits."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import BaseCrossValidator

from .config import AUDIO_DIR, CLASSES, DURATION, META_CSV, SR


# ------------------------------------------------------------------ load
def load_metadata(meta_csv: Path = META_CSV, audio_dir: Path = AUDIO_DIR,
                  only_esc10: bool = True) -> pd.DataFrame:
    """Read the official ESC-50 metadata and keep the ESC-10 subset.

    The `esc10` column of the official metadata is the definition of the
    ESC-10 subset, so no manual list of files is used anywhere.
    """
    meta = pd.read_csv(meta_csv)
    if only_esc10:
        meta = meta[meta["esc10"]].copy()
    meta["path"] = meta["filename"].apply(lambda f: str(Path(audio_dir) / f))
    # the ESC-50 `target` column indexes all 50 classes; for ESC-10 we need a
    # 0..9 label that matches the CLASSES order used everywhere else
    class_to_label = {c: i for i, c in enumerate(CLASSES)}
    meta["label"] = meta["category"].map(class_to_label)
    if meta["label"].isna().any():
        unknown = sorted(meta.loc[meta["label"].isna(), "category"].unique())
        raise ValueError(f"categories outside CLASSES: {unknown}")
    meta["label"] = meta["label"].astype(int)
    meta = meta.reset_index(drop=True)
    return meta


# ------------------------------------------------------------------ clean
def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_dataset(df: pd.DataFrame, verbose: bool = True):
    """Audit the audio files and drop anything unusable.

    Checks performed
    ----------------
    * file exists and is a readable WAV,
    * duration equals the expected 5 seconds,
    * the signal is not silent (clipping-free but non-constant),
    * duplicate files (identical MD5) are reported,
    * the label column has no missing values.

    Returns the cleaned frame plus a tidy report table so the notebook can
    print exactly what was checked and what was removed.
    """
    rows = []
    keep = []
    seen_hash: dict[str, str] = {}
    for _, r in df.iterrows():
        rec = {"filename": r["filename"], "exists": Path(r["path"]).is_file()}
        ok = rec["exists"]
        if ok:
            try:
                info = sf.info(r["path"])
                rec["duration_s"] = round(info.frames / info.samplerate, 3)
                rec["samplerate"] = info.samplerate
                rec["channels"] = info.channels
            except Exception as exc:                      # unreadable file
                rec["error"] = type(exc).__name__
                ok = False
        if ok:
            rec["duration_ok"] = abs(rec["duration_s"] - DURATION) < 0.01
            ok = ok and rec["duration_ok"]
        if ok:
            y, _ = sf.read(r["path"], always_2d=False)
            y = y.mean(axis=1) if y.ndim > 1 else y
            rec["peak"] = float(np.max(np.abs(y)))
            rec["rms"] = float(np.sqrt(np.mean(y ** 2)))
            rec["silent"] = rec["rms"] < 1e-4
            digest = _md5(r["path"])
            rec["duplicate_of"] = seen_hash.get(digest, "")
            seen_hash.setdefault(digest, r["filename"])
            ok = ok and not rec["silent"] and not rec["duplicate_of"]
        rec["usable"] = bool(ok)
        rows.append(rec)
        if ok:
            keep.append(r)

    report = pd.DataFrame(rows)
    cleaned = pd.DataFrame(keep).reset_index(drop=True)
    if verbose:
        print(f"files checked        : {len(report)}")
        print(f"usable files         : {int(report['usable'].sum())}")
        dur = report.get("duration_ok")
        print(f"expected duration    : {DURATION:.1f} s "
              f"(all match: {bool(dur.all()) if dur is not None else 'n/a'})")
        print(f"silent files         : {int(report['silent'].sum()) if 'silent' in report else 0}")
        print(f"duplicate files      : "
              f"{int((report['duplicate_of'] != '').sum()) if 'duplicate_of' in report else 0}")
        print(f"missing labels       : {int(cleaned['category'].isna().sum())}")
    return cleaned, report


# ------------------------------------------------------------------ splits
class OfficialFoldSplitter(BaseCrossValidator):
    """Cross-validator that reproduces the five official ESC-50 folds.

    The dataset ships with a `fold` column (1..5) that was built by the
    authors to be balanced, so we reuse it instead of inventing a random
    split.  Every fold is used once as the test set.
    """

    def __init__(self, fold_ids):
        self.fold_ids = np.asarray(fold_ids)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(np.unique(self.fold_ids))

    def split(self, X=None, y=None, groups=None):
        for k in sorted(np.unique(self.fold_ids)):
            test = np.flatnonzero(self.fold_ids == k)
            train = np.flatnonzero(self.fold_ids != k)
            yield train, test


def fold_splitter(df: pd.DataFrame) -> OfficialFoldSplitter:
    return OfficialFoldSplitter(df["fold"].to_numpy())
