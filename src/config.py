"""Central configuration for the ESC-10 Pattern Recognition project.

Every module and the Streamlit dashboard read their paths and audio
parameters from here, so the notebook, the training script and the app
can never drift apart.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
# the 400 ESC-10 clips live here; the folder can be moved and pointed to with
# the ESC10_AUDIO_DIR environment variable, since the audio is not committed
AUDIO_DIR = Path(os.environ.get("ESC10_AUDIO_DIR", DATA_DIR / "audio"))
META_CSV = DATA_DIR / "esc10_meta.csv"              # official metadata, esc10 column
DEMO_DIR = DATA_DIR / "demo_samples"                # 10 small clips shipped with the repo
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_CSV = PROCESSED_DIR / "esc10_features.csv"
ARTIFACT_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

for _d in (PROCESSED_DIR, ARTIFACT_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------- audio / features
SR = 22_050          # working sample rate (clips are 44.1 kHz, 5 s)
DURATION = 5.0       # ESC-50 clips are all exactly 5 seconds
N_MELS = 40          # mel bands used for the log-mel summary
N_MFCC = 20          # cepstral coefficients

# ------------------------------------------------------------- experiment
SEED = 42
N_FOLDS = 5          # the five official ESC-50 folds
CLASSES = [
    "chainsaw", "clock_tick", "crackling_fire", "crying_baby", "dog",
    "helicopter", "rain", "rooster", "sea_waves", "sneezing",
]

# dataset source, used in the README and the report
DATASET_URL = "https://github.com/karolpiczak/ESC-50"
