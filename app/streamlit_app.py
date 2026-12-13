"""ESC-10 Sound Lab - interactive dashboard for the Pattern Recognition project.

Run it from the project root with:

    streamlit run app/streamlit_app.py

Pages
-----
Predict a sound      upload a clip or pick one of the bundled clips, then see the
                     classification, the clustering, the evidence, the stress test
                     and what every model says about that clip
Batch prediction     many clips at once, exported as CSV or a short report
Data analysis        the dataset itself: balance, folds, spectra, PCA
Model comparison     the measured cross-validation results of all seven models
Clustering           K-means diagnostics and cluster/class agreement
About                the team, the course and how to run everything
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACT_DIR, DEMO_DIR, FEATURES_CSV, SR  # noqa: E402
from src.explain import (neighbour_agreement, nearest_neighbours,  # noqa: E402
                         novelty_score, novelty_threshold)
from src.features import extract_features, load_audio  # noqa: E402
from src.deep import AST_CAVEAT, load_deep_results  # noqa: E402
from src.recommend import reliability_score  # noqa: E402
from src.robustness import stability_score, stress_test  # noqa: E402

st.set_page_config(page_title="ESC-10 Sound Lab", page_icon="🎧", layout="wide")

PAGES = ["Predict a sound", "Batch prediction", "Data analysis",
         "Model comparison", "Deep learning", "Clustering", "About"]
SHORT = {"Support Vector Machine (RBF)": "SVM (RBF)",
         "K-Nearest Neighbours (k=5)": "KNN (k=5)",
         "Random Forest (300 trees)": "Random Forest",
         "Multi-Layer Perceptron": "MLP",
         "Gaussian Naive Bayes": "Gaussian NB",
         "Logistic Regression": "Logistic Regression",
         "Decision Tree": "Decision Tree"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 500px at 12% -8%, rgba(139,124,255,0.22), transparent 60%),
    radial-gradient(900px 480px at 92% 4%, rgba(0,209,178,0.16), transparent 62%),
    linear-gradient(180deg, #080B14 0%, #0A0F1C 55%, #070A11 100%);
}
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0C1120 0%, #0A0E19 100%);
  border-right: 1px solid rgba(139,124,255,0.22);
}
.hero {
  padding: 26px 30px; border-radius: 22px; margin-bottom: 6px;
  background: linear-gradient(120deg, rgba(139,124,255,0.22), rgba(0,209,178,0.12) 55%, rgba(8,11,20,0.2));
  border: 1px solid rgba(139,124,255,0.28);
  box-shadow: 0 18px 50px rgba(0,0,0,0.45);
}
.hero h1 { font-size: 2.15rem; font-weight: 800; margin: 0; letter-spacing: -0.5px;
  background: linear-gradient(90deg, #FFFFFF, #B9AFFF 60%, #6FE7D2);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #A9B3CC; margin: 8px 0 0 0; font-size: 0.98rem; }
.badges { margin-top: 14px; }
.badge { display: inline-block; padding: 5px 12px; margin: 3px 6px 0 0; border-radius: 999px;
  font-size: 0.76rem; font-weight: 600; color: #D6D9FF;
  background: rgba(139,124,255,0.14); border: 1px solid rgba(139,124,255,0.35); }
.card { padding: 18px 20px; border-radius: 18px; height: 100%;
  background: linear-gradient(160deg, rgba(20,27,45,0.95), rgba(13,18,31,0.95));
  border: 1px solid rgba(255,255,255,0.07); box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
.card .label { color: #8E9AB5; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; }
.card .value { color: #FFFFFF; font-size: 1.9rem; font-weight: 800; margin-top: 6px; }
.card .hint { color: #6FE7D2; font-size: 0.82rem; margin-top: 4px; }
.rank-row { display: flex; align-items: center; gap: 14px; padding: 10px 0;
  border-bottom: 1px solid rgba(255,255,255,0.05); }
.rank-name { width: 250px; color: #E9EDF9; font-size: 0.9rem; }
.rank-bar { flex: 1; height: 10px; border-radius: 999px; background: rgba(255,255,255,0.07); }
.rank-fill { height: 10px; border-radius: 999px;
  background: linear-gradient(90deg, #8B7CFF, #6FE7D2); }
.rank-value { width: 76px; text-align: right; color: #FFFFFF; font-weight: 700; font-size: 0.9rem; }
.tag { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
.tag-accept { background: rgba(0,209,178,0.16); color: #6FE7D2; border: 1px solid rgba(0,209,178,0.4); }
.tag-review { background: rgba(255,196,0,0.14); color: #FFD166; border: 1px solid rgba(255,196,0,0.38); }
.tag-unsure { background: rgba(255,99,99,0.14); color: #FF8A8A; border: 1px solid rgba(255,99,99,0.38); }
.team { direction: rtl; text-align: right; color: #E9EDF9; font-size: 1.05rem; line-height: 2.05; }
.team span { display: block; }
.muted { color: #8E9AB5; font-size: 0.85rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#8B7CFF", "#6FE7D2", "#FFD166", "#FF8A8A",
                                       "#7FB3FF", "#C792EA", "#9BE564", "#FF9F68",
                                       "#66D9EF", "#F5A3C7"]


# --------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading the trained models ...")
def load_bundle():
    path = ARTIFACT_DIR / "esc10_bundle.joblib"
    if not path.is_file():
        st.error("No trained models found. Run `python -m src.pipeline` first, then reload.")
        st.stop()
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_feature_table() -> pd.DataFrame:
    return pd.read_csv(FEATURES_CSV) if FEATURES_CSV.is_file() else pd.DataFrame()


BUNDLE = load_bundle()
MODELS = BUNDLE["models"]
COLS = BUNDLE["feature_columns"]
CLASS_NAMES = BUNDLE["classes"]
METRICS = BUNDLE["metrics"]
X_TRAIN = BUNDLE["X_train"]
X_TRAIN_SCALED = BUNDLE["X_train_scaled"]
Y_TRAIN = BUNDLE["y_train"]
FILENAMES = BUNDLE["filenames"]
SCALER = BUNDLE["scaler"]
PCA = BUNDLE["pca"]
PCA_PROJ = BUNDLE["pca_projection"]
KMEANS = BUNDLE["kmeans"]
CLUSTER_LABELS = BUNDLE["cluster_labels"]
FEATURE_TABLE = load_feature_table()
DEEP = load_deep_results()          # the appendix results, None until the notebook's section 15 ran
MEL_IDX = [i for i, c in enumerate(COLS) if c.startswith("mel_mean_")]
NOV_THRESHOLD = novelty_threshold(X_TRAIN_SCALED)


# ------------------------------------------------------------------ helpers
def hero(title: str, subtitle: str, badges: list[str]) -> None:
    chips = "".join(f'<span class="badge">{b}</span>' for b in badges)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>'
                f'<div class="badges">{chips}</div></div>', unsafe_allow_html=True)


def cards(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, hint) in zip(cols, items):
        col.markdown(f'<div class="card"><div class="label">{label}</div>'
                     f'<div class="value">{value}</div>'
                     f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)


def features_from_bytes(data: bytes, suffix: str = ".wav"):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        tmp = Path(fh.name)
    try:
        wave, sr = load_audio(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    feats = extract_features(wave, sr)
    return wave, np.array([[feats[c] for c in COLS]], dtype=np.float64)


def analyse(wave: np.ndarray, x_raw: np.ndarray, model_name: str) -> dict:
    model = MODELS[model_name]
    proba = model.predict_proba(x_raw)[0]
    order = np.argsort(proba)[::-1]
    predicted = CLASS_NAMES[int(order[0])]

    x_scaled = SCALER.transform(x_raw)
    nn = nearest_neighbours(X_TRAIN_SCALED, Y_TRAIN, FILENAMES, CLASS_NAMES,
                            x_scaled[0], k=5)
    agreement = neighbour_agreement(nn, predicted)
    novelty = novelty_score(X_TRAIN_SCALED, x_scaled[0], threshold=NOV_THRESHOLD)
    rel = reliability_score(float(proba[order[0]]), agreement, novelty)

    def predict_wave(w):
        f = extract_features(w, SR)
        p = model.predict_proba(np.array([[f[c] for c in COLS]], dtype=np.float64))[0]
        return CLASS_NAMES[int(np.argmax(p))], float(np.max(p))

    stress = stress_test(predict_wave, wave, SR)
    return {
        "predicted": predicted,
        "confidence": float(proba[order[0]]),
        "top3": [(CLASS_NAMES[i], float(proba[i])) for i in order[:3]],
        "proba": proba,
        "neighbours": nn,
        "agreement": agreement,
        "novelty": novelty,
        "reliability": rel,
        "stress": stress,
        "stability": stability_score(stress),
        "cluster": int(KMEANS.predict(x_scaled)[0]),
        "pca_point": PCA.transform(x_scaled)[0],
    }


def all_models_view(x_raw: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, model in MODELS.items():
        p = model.predict_proba(x_raw)[0]
        rows.append({"model": SHORT.get(name, name), "prediction": CLASS_NAMES[int(np.argmax(p))],
                     "confidence": round(float(p.max()) * 100, 1)})
    return pd.DataFrame(rows).sort_values("confidence", ascending=False)


def reliability_gauge(score: float) -> go.Figure:
    colour = "#6FE7D2" if score >= 70 else ("#FFD166" if score >= 50 else "#FF8A8A")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": " / 100"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
               "bgcolor": "rgba(255,255,255,0.04)",
               "steps": [{"range": [0, 50], "color": "rgba(255,99,99,0.12)"},
                         {"range": [50, 70], "color": "rgba(255,196,0,0.12)"},
                         {"range": [70, 100], "color": "rgba(0,209,178,0.12)"}]}))
    fig.update_layout(height=240, margin=dict(l=16, r=16, t=36, b=8),
                      title="Reliability", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#E9EDF9"))
    return fig


def mel_figure(wave: np.ndarray, title: str) -> go.Figure:
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=wave, sr=SR, n_mels=40, fmax=SR / 2), ref=np.max)
    fig = px.imshow(mel, origin="lower", aspect="auto", color_continuous_scale="Magma",
                    labels={"x": "frame", "y": "mel band", "color": "dB"})
    fig.update_layout(height=300, title=title, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def neighbour_profile_figure(nn: pd.DataFrame, x_raw: np.ndarray) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=list(range(40)), y=x_raw[0][MEL_IDX], name="this clip",
                    line=dict(width=3, color="#FFD166"))
    for _, row in nn.head(3).iterrows():
        idx = FILENAMES.index(row["filename"])
        fig.add_scatter(x=list(range(40)), y=X_TRAIN[idx][MEL_IDX],
                        name=f"{row['label']} ({row['distance']:.2f})",
                        line=dict(width=1.4, dash="dot"))
    fig.update_layout(height=300, xaxis_title="mel band", yaxis_title="mean dB",
                      title="Spectrum of this clip against its nearest known clips",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(font=dict(size=9)))
    return fig


def pca_figure(point=None, label: str = "", colour_by: str = "class") -> go.Figure:
    df = pd.DataFrame({"PC1": PCA_PROJ[:, 0], "PC2": PCA_PROJ[:, 1],
                       "class": [CLASS_NAMES[i] for i in Y_TRAIN],
                       "cluster": [f"cluster {c}" for c in CLUSTER_LABELS]})
    fig = px.scatter(df, x="PC1", y="PC2", color=colour_by, opacity=0.55, height=420)
    if point is not None:
        fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers",
                        marker=dict(size=18, symbol="star", color="#FFD166",
                                    line=dict(width=1.5, color="#FFFFFF")),
                        name=f"this clip: {label}")
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(font=dict(size=9)))
    return fig


def leaderboard_html(metric_col: str = "accuracy_mean") -> str:
    ranked = METRICS.sort_values(metric_col, ascending=False)
    rows = []
    for i, (_, r) in enumerate(ranked.iterrows(), start=1):
        pct = r[metric_col] * 100
        rows.append(
            f'<div class="rank-row"><div class="rank-name">{i}. {SHORT.get(r["model"], r["model"])}'
            f'</div><div class="rank-bar"><div class="rank-fill" style="width:{pct:.1f}%"></div>'
            f'</div><div class="rank-value">{pct:.1f}%</div></div>')
    return "".join(rows)


def demo_files() -> list[Path]:
    if DEMO_DIR.is_dir():
        return sorted(p for p in DEMO_DIR.iterdir()
                      if p.suffix.lower() in {".mp3", ".wav", ".ogg"})
    return []


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------- pages
def page_predict():
    hero("ESC-10 Sound Lab",
         "Classify an environmental sound with KNN, SVM and six more models - and see how much "
         "the system trusts its own answer.",
         ["KNN", "SVM", "K-means", "176 hand-crafted features", "no pretrained model",
          "5 official folds"])

    cards([("Recommended model", SHORT.get(BUNDLE["recommended_model"]),
            f'{METRICS.set_index("model").loc[BUNDLE["recommended_model"], "accuracy_mean"] * 100:.1f}% accuracy'),
           ("Dataset", "400 clips", "10 classes, 5 s each"),
           ("Features", "176", "log-mel + MFCC + spectral"),
           ("Classes", "10", "chainsaw ... sneezing")])

    st.write("")
    left, right = st.columns([1, 2.1])
    with left:
        st.markdown("#### Input")
        model_name = st.selectbox("Classifier", list(MODELS),
                                  index=list(MODELS).index(BUNDLE["recommended_model"]),
                                  help=BUNDLE["recommendation_reason"])
        source = st.radio("Source", ["Upload a file", "Use a bundled clip"], horizontal=True,
                          index=1 if st.query_params.get("demo") == "1" else 0)
        uploaded = None
        demo_choice = None
        if source == "Upload a file":
            uploaded = st.file_uploader("Audio clip (wav, mp3, flac, ogg, m4a)",
                                        type=["wav", "mp3", "flac", "ogg", "m4a"])
        else:
            demos = demo_files()
            if demos:
                demo_choice = st.selectbox("Bundled clip", [p.name for p in demos])
            else:
                st.warning("No bundled clips found in data/demo_samples.")
        st.caption("Any length is cropped or padded to 5 s, converted to mono at 22.05 kHz and "
                   "peak-normalised, exactly like the training data.")

    if uploaded is None and not demo_choice:
        with right:
            st.info("Upload a clip or pick one of the bundled clips to start.")
            st.plotly_chart(pca_figure(), use_container_width=True)
        return

    if demo_choice:
        path = DEMO_DIR / demo_choice
        data, suffix, name = path.read_bytes(), path.suffix, f"{path.stem} (bundled clip)"
    else:
        data, suffix, name = uploaded.getvalue(), Path(uploaded.name).suffix or ".wav", uploaded.name

    wave, x_raw = features_from_bytes(data, suffix)
    res = analyse(wave, x_raw, model_name)
    tag = res["reliability"]["decision"]

    with right:
        cards([("Prediction", res["predicted"], f"{res['confidence'] * 100:.1f}% confidence"),
               ("Cluster", f"#{res['cluster']}", f"K-means · novelty {res['novelty']:.2f}"),
               ("Stability", f"{res['stability'] * 100:.0f}%", "across 7 degradations"),
               ("Reliability", f"{res['reliability']['score']:.0f}/100", tag)])
        st.audio(data)
        st.plotly_chart(mel_figure(wave, f"Log-mel spectrogram - {name}"), use_container_width=True)

        st.markdown("#### Why this answer")
        st.markdown(f'<div class="card"><div class="label">reliability explanation</div>'
                    f'<div style="margin-top:8px;color:#E9EDF9">{res["reliability"]["explanation"]}'
                    f'</div></div>', unsafe_allow_html=True)
        g1, g2 = st.columns([1, 1.5])
        with g1:
            st.plotly_chart(reliability_gauge(res["reliability"]["score"]),
                            use_container_width=True)
        with g2:
            st.dataframe(res["neighbours"], hide_index=True, use_container_width=True)
            st.caption("The five closest training clips. When they disagree with the prediction, "
                       "the answer is less trustworthy.")
        st.plotly_chart(neighbour_profile_figure(res["neighbours"], x_raw),
                        use_container_width=True)

    st.markdown("#### What every model says about this clip")
    st.dataframe(all_models_view(x_raw), hide_index=True, use_container_width=True)
    st.caption("Seven classifiers, one clip. Agreement between models is another signal: "
               "a split vote usually means a hard clip.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Class probabilities")
        prob_df = pd.DataFrame({"class": CLASS_NAMES, "probability": res["proba"]})
        st.plotly_chart(px.bar(prob_df.sort_values("probability"), x="probability", y="class",
                               orientation="h", range_x=[0, 1], height=320),
                        use_container_width=True)
    with c2:
        st.markdown("#### Robustness stress test")
        st.dataframe(res["stress"], hide_index=True, use_container_width=True)
        st.caption("Gain changes do not move the prediction because the features are "
                   "peak-normalised; noise, filtering and shifts can.")

    st.plotly_chart(pca_figure(res["pca_point"], res["predicted"]), use_container_width=True)

    summary = pd.DataFrame([{
        "file": name, "model": model_name, "prediction": res["predicted"],
        "confidence": round(res["confidence"], 3),
        "second_choice": res["top3"][1][0],
        "second_probability": round(res["top3"][1][1], 3),
        "cluster": res["cluster"],
        "neighbour_agreement": round(res["agreement"], 2),
        "novelty": round(res["novelty"], 2),
        "reliability": res["reliability"]["score"],
        "decision": res["reliability"]["decision"],
        "stability": round(res["stability"], 2)}])
    st.download_button("⬇️ Download this result (CSV)", to_csv_bytes(summary),
                       file_name=f"{Path(name).stem}_prediction.csv", mime="text/csv")


def page_batch():
    hero("Batch prediction",
         "Drop a folder of recordings, get one row per file, and export the whole table.",
         ["many clips at once", "CSV export", "short report", "reliability per clip"])

    model_name = st.selectbox("Classifier", list(MODELS),
                              index=list(MODELS).index(BUNDLE["recommended_model"]))
    mode = st.radio("Source", ["Upload files", "Use the bundled clips"], horizontal=True,
                    index=1 if st.query_params.get("demo") == "1" else 0)
    files: list[tuple[str, bytes, str]] = []
    if mode == "Upload files":
        uploaded = st.file_uploader("Audio clips", type=["wav", "mp3", "flac", "ogg", "m4a"],
                                    accept_multiple_files=True)
        files = [(f.name, f.getvalue(), Path(f.name).suffix or ".wav") for f in uploaded or []]
    else:
        files = [(f"{p.stem} (bundled)", p.read_bytes(), p.suffix) for p in demo_files()]

    if not files:
        st.info("Upload files or switch to the bundled clips.")
        return

    progress = st.progress(0.0, text="Extracting features and classifying ...")
    rows = []
    for i, (name, data, suffix) in enumerate(files, start=1):
        wave, x_raw = features_from_bytes(data, suffix)
        res = analyse(wave, x_raw, model_name)
        rows.append({"file": name, "prediction": res["predicted"],
                     "confidence": round(res["confidence"], 3),
                     "second_choice": res["top3"][1][0],
                     "cluster": res["cluster"],
                     "neighbour_agreement": round(res["agreement"], 2),
                     "reliability": res["reliability"]["score"],
                     "decision": res["reliability"]["decision"],
                     "stability": round(res["stability"], 2)})
        progress.progress(i / len(files), text=f"{i}/{len(files)} clips")

    table = pd.DataFrame(rows)
    cards([("clips classified", str(len(table)), "one row per file"),
           ("accepted", str(int((table["decision"] == "accept").sum())), "high reliability"),
           ("needs a human", str(int((table["decision"] != "accept").sum())), "review or unsure"),
           ("mean confidence", f'{table["confidence"].mean() * 100:.1f}%', "of the chosen class")])

    st.dataframe(table, hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        counts = table["prediction"].value_counts().reset_index()
        counts.columns = ["class", "clips"]
        st.plotly_chart(px.bar(counts, x="class", y="clips", height=320,
                               title="Predicted classes"), use_container_width=True)
    with c2:
        st.plotly_chart(px.scatter(table, x="confidence", y="reliability", color="decision",
                                   hover_data=["file"], height=320,
                                   title="Confidence against reliability"),
                        use_container_width=True)
    st.download_button("⬇️ Download all results (CSV)", to_csv_bytes(table),
                       file_name="batch_predictions.csv", mime="text/csv")
    report = io.StringIO()
    report.write("# ESC-10 batch prediction report\n\n")
    report.write(f"model: {model_name}\nclips: {len(table)}\n\n")
    report.write(table.to_markdown(index=False))
    st.download_button("⬇️ Download a short report (Markdown)", report.getvalue().encode("utf-8"),
                       file_name="batch_report.md", mime="text/markdown")


def page_data():
    hero("Data analysis",
         "ESC-10: 400 five-second recordings, ten classes, five official folds.",
         ["40 clips per class", "5 folds of 80", "44.1 kHz mono", "no missing files"])

    cards([("clips", "400", "all usable"),
           ("classes", "10", "40 clips each"),
           ("official folds", "5", "80 clips each"),
           ("features", "176", "per clip")])

    if FEATURE_TABLE.empty:
        st.warning("Run `python -m src.pipeline` to build the feature table.")
        return

    c1, c2 = st.columns(2)
    with c1:
        counts = (FEATURE_TABLE.groupby("category").size().reset_index(name="clips")
                  .sort_values("clips"))
        st.plotly_chart(px.bar(counts, x="clips", y="category", orientation="h", height=360,
                               title="Clips per class"), use_container_width=True)
    with c2:
        fold_tab = pd.crosstab(FEATURE_TABLE["fold"], FEATURE_TABLE["category"])
        st.plotly_chart(px.imshow(fold_tab.values, x=list(fold_tab.columns),
                                  y=[f"fold {i}" for i in fold_tab.index], text_auto=True,
                                  aspect="auto", color_continuous_scale="Inferno", height=360,
                                  title="Clips per fold and class",
                                  labels={"x": "class", "y": "fold"}),
                        use_container_width=True)

    mel_cols = [c for c in FEATURE_TABLE.columns if c.startswith("mel_mean_")]
    profile = FEATURE_TABLE.groupby("category")[mel_cols].mean().loc[CLASS_NAMES]
    st.plotly_chart(px.imshow(profile.values, x=[f"{i}" for i in range(len(mel_cols))],
                              y=list(profile.index), aspect="auto",
                              color_continuous_scale="Viridis", height=380,
                              title="Mean log-mel spectrum per class (dB)",
                              labels={"x": "mel band", "y": ""}),
                    use_container_width=True)

    st.markdown("#### Feature groups")
    groups = {"log-mel means": "mel_mean", "log-mel std": "mel_std",
              "MFCC means": "mfcc_mean", "MFCC std": "mfcc_std",
              "delta-MFCC means": "dmfcc_mean", "delta-MFCC std": "dmfcc_std",
              "spectral descriptors": ("centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"),
              "flux / quality": ("flux", "silence", "loudness")}
    rows = []
    for label, pref in groups.items():
        n = len([c for c in COLS if c.startswith(pref)]) if isinstance(pref, str) else \
            len([c for c in COLS if c.startswith(pref)])
        rows.append({"group": label, "features": n})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.plotly_chart(pca_figure(), use_container_width=True)
    st.caption("PCA of the 176 standardised features. Overlapping classes are the reason no "
               "classifier reaches 100% on this dataset.")


def page_models():
    hero("Model comparison",
         "Every number is a mean over the five official ESC-50 folds, measured in the notebook.",
         ["7 classifiers", "5-fold CV", "nested tuning", "out-of-fold confusion matrices"])

    best = METRICS.iloc[0]
    cards([("best model", SHORT.get(best["model"]), f'{best["accuracy_mean"] * 100:.1f}% accuracy'),
           ("best macro F1", f'{best["f1_macro_mean"] * 100:.1f}%', "10 classes, equal weight"),
           ("worst model", SHORT.get(METRICS.iloc[-1]["model"]),
            f'{METRICS.iloc[-1]["accuracy_mean"] * 100:.1f}% accuracy'),
           ("fold spread", f'±{best["accuracy_std"] * 100:.1f}%', "standard deviation")])

    st.markdown("#### Leaderboard")
    st.markdown(f'<div class="card">{leaderboard_html()}</div>', unsafe_allow_html=True)

    view = METRICS[["model", "accuracy_mean", "accuracy_std", "precision_macro_mean",
                    "recall_macro_mean", "f1_macro_mean", "f1_macro_std", "f1_weighted_mean"]]
    st.dataframe(view.round(3), hide_index=True, use_container_width=True)

    order = METRICS.sort_values("f1_macro_mean")
    fig = go.Figure()
    fig.add_bar(x=order["accuracy_mean"] * 100, y=order["model"], orientation="h",
                name="accuracy %", error_x=dict(array=order["accuracy_std"] * 100),
                marker_color="#8B7CFF")
    fig.add_bar(x=order["f1_macro_mean"] * 100, y=order["model"], orientation="h",
                name="macro F1 %", error_x=dict(array=order["f1_macro_std"] * 100),
                marker_color="#6FE7D2")
    fig.update_layout(barmode="group", height=420, xaxis_title="%",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Confusion matrix")
    choice = st.selectbox("Model", list(MODELS),
                          index=list(MODELS).index(BUNDLE["recommended_model"]))
    cm = np.asarray(BUNDLE["confusions"][choice])
    st.plotly_chart(px.imshow(cm, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, aspect="auto",
                              color_continuous_scale="Magma_r",
                              labels={"x": "predicted", "y": "true"}),
                    use_container_width=True)
    st.caption("Out-of-fold predictions: every clip was classified by a model that never saw it.")
    st.dataframe(BUNDLE["per_class"][choice].round(3), use_container_width=True)

    st.markdown("#### Hyper-parameter tuning (nested cross-validation)")
    st.dataframe(BUNDLE["tuning"].round(3), hide_index=True, use_container_width=True)
    st.caption("The grid search runs inside each training fold only, so the score is not optimistic.")

    imp_path = PROJECT_ROOT / "results" / "permutation_importance.csv"
    if imp_path.is_file():
        imp = pd.read_csv(imp_path).head(15).iloc[::-1]
        st.plotly_chart(px.bar(imp, x="importance_mean", y="feature", orientation="h",
                               height=430, color_discrete_sequence=["#FFD166"],
                               labels={"importance_mean": "accuracy drop when shuffled"}),
                        use_container_width=True)


def page_deep():
    hero("Deep learning - the extra layer",
         "Two CNNs trained from scratch on the log-mel spectrogram, and transfer learning from a "
         "pretrained Audio Spectrogram Transformer. Same 400 clips, same five official folds, same "
         "5 s signal as the course algorithms - so the numbers line up.",
         ["beyond the course algorithms", "CNNs from scratch", "AST transfer learning",
          "same five folds", "upper bound, stated plainly"])

    if DEEP is None:
        st.warning("The deep results are not built yet. Run section 15 of "
                   "`notebooks/ESC10_Pattern_Recognition.ipynb`; it writes "
                   "`results/deep_metrics.csv`, which this page reads.")
        return

    table = DEEP["table"].sort_values("accuracy_mean", ascending=False).reset_index(drop=True)
    best = table.iloc[0]
    best_classic = METRICS.iloc[0]
    gain = (best["accuracy_mean"] - best_classic["accuracy_mean"]) * 100
    cards([("best deep model", best["model"], f'{best["accuracy_mean"] * 100:.1f}% accuracy'),
           ("course algorithms", SHORT.get(best_classic["model"]),
            f'{best_classic["accuracy_mean"] * 100:.1f}% accuracy'),
           ("difference", f'{gain:+.1f} points', "same clips, same folds"),
           ("fold spread", f'±{best["accuracy_std"] * 100:.1f}%', "standard deviation")])

    st.markdown('<div class="card"><div class="label">how to read this page</div>'
                '<div style="margin-top:8px;color:#E9EDF9">The project is carried by the course '
                'algorithms on the Model comparison page: hand-crafted features, KNN, SVM and '
                'K-means, no pretrained model anywhere. This page is the addition the team asked '
                'for. Nothing about the comparison changes - the deep models see the same clips and '
                'are scored on the same held-out folds - but they read the spectrogram instead of a '
                'summary of it, and the last one starts from weights trained on AudioSet.</div></div>',
                unsafe_allow_html=True)

    # ---------------------------------------------------------- the models
    st.markdown("#### The three models, and how each one was trained")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="card"><div class="label">D1 - small CNN</div>'
                    '<div style="margin-top:8px;color:#E9EDF9">Three convolution blocks with batch '
                    'normalisation and pooling, then one linear layer. It sees the 64 x 128 log-mel '
                    'image of a clip, so time is preserved instead of being averaged away.</div>'
                    '<div class="hint" style="margin-top:8px">trained from scratch, 40 epochs, '
                    '320 clips per fold</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="label">D2 - deeper CNN + augmentation</div>'
                    '<div style="margin-top:8px;color:#E9EDF9">One more block and more channels, and '
                    'every batch is randomly shifted in time, given background noise, given a gain '
                    'change and partly masked, so the network cannot memorise the same 320 clips.'
                    '</div><div class="hint" style="margin-top:8px">trained from scratch, 35 '
                    'epochs, augmented batches</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="card"><div class="label">D3 - AST transfer learning</div>'
                    '<div style="margin-top:8px;color:#E9EDF9">The Audio Spectrogram Transformer '
                    'pretrained on AudioSet, frozen: each clip becomes one 768-number embedding and '
                    'only a logistic regression on top of it is trained.</div>'
                    '<div class="hint" style="margin-top:8px">86 M frozen parameters, logistic '
                    'head, 5 folds</div></div>', unsafe_allow_html=True)

    st.dataframe(table[["model", "accuracy_mean", "accuracy_std", "f1_macro_mean",
                        "parameters", "epochs", "note"]].round(3),
                 hide_index=True, use_container_width=True)
    st.caption("Mean ± standard deviation over the five official ESC-50 folds, exactly like the "
               "classical table. Every number comes from section 15 of the notebook.")

    # ------------------------------------------------------ vs the classical
    st.markdown("#### Accuracy next to the course algorithms")
    comp = pd.DataFrame({
        "model": list(METRICS["model"]) + list(table["model"]),
        "accuracy": list(METRICS["accuracy_mean"]) + list(table["accuracy_mean"]),
        "group": ["course algorithms"] * len(METRICS) + ["deep learning"] * len(table)})
    comp = comp.sort_values("accuracy")
    fig = px.bar(comp, x="accuracy", y="model", orientation="h", color="group",
                 color_discrete_map={"course algorithms": "#8B7CFF", "deep learning": "#6FE7D2"},
                 height=470, range_x=[0, 1.05],
                 labels={"accuracy": "mean accuracy over the five folds", "model": ""})
    fig.update_layout(legend=dict(orientation="h", y=1.09))
    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------ training curves
    if DEEP.get("history") is not None:
        st.markdown("#### Training curves (fold 1)")
        hist = DEEP["history"]
        h1, h2 = st.columns(2)
        with h1:
            st.plotly_chart(px.line(hist, x="epoch", y="loss", color="model", height=320,
                                    title="training loss",
                                    labels={"loss": "cross-entropy loss", "epoch": "epoch"}),
                            use_container_width=True)
        with h2:
            st.plotly_chart(px.line(hist, x="epoch", y="train_accuracy", color="model", height=320,
                                    title="training accuracy",
                                    labels={"train_accuracy": "accuracy on the training folds"}),
                            use_container_width=True)
        st.caption("Both networks fit their training folds almost perfectly, which is why the "
                   "held-out fold is the only number that counts. The augmentation of D2 is what "
                   "keeps its curve lower and its test score higher.")

    # ------------------------------------------------- confusion + per class
    st.markdown("#### Where each deep model still fails")
    if DEEP["confusions"]:
        pick = st.selectbox("Deep model", list(DEEP["confusions"]), key="deep_cm")
        left, right = st.columns([1, 1])
        with left:
            cm = np.asarray(DEEP["confusions"][pick])
            st.plotly_chart(px.imshow(cm, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True,
                                      aspect="auto", color_continuous_scale="Magma_r", height=430,
                                      labels={"x": "predicted", "y": "true"}),
                            use_container_width=True)
        with right:
            pc = DEEP.get("per_class", {}).get(pick)
            if pc is not None:
                rows = [c for c in CLASS_NAMES if c in pc.index]
                chart = pc.loc[rows, "f1-score"].reset_index()
                chart.columns = ["class", "f1"]
                chart = chart.sort_values("f1")
                st.plotly_chart(px.bar(chart, x="f1", y="class", orientation="h", range_x=[0, 1],
                                       height=430, color_discrete_sequence=["#6FE7D2"],
                                       title="per-class F1"),
                                use_container_width=True)
        if pc is not None:
            st.dataframe(pc.round(3), use_container_width=True)
        st.caption("Out-of-fold predictions: every clip was classified by a model that never saw "
                   "it, on the same folds the classical models used.")

    # ------------------------------------------------------------ the t-SNE
    if DEEP.get("tsne") is not None:
        st.markdown("#### Why a linear head is enough on the transformer's embeddings")
        st.plotly_chart(px.scatter(DEEP["tsne"], x="x", y="y", color="class", height=470,
                                   opacity=0.82, labels={"x": "", "y": ""}),
                        use_container_width=True)
        st.caption("The 400 clips in the frozen transformer's embedding space, projected to two "
                   "dimensions. The classes are almost separated before any classifier is trained, "
                   "which is the visual reason a logistic regression on top scores what it scores.")

    # -------------------------------------------------------------- caveat
    st.markdown('<div class="card"><div class="label">the caveat that belongs with the top number'
                '</div><div style="margin-top:8px;color:#E9EDF9">' + AST_CAVEAT + '</div></div>',
                unsafe_allow_html=True)
    st.caption("Two reductions for a CPU-only machine are stated in the notebook rather than hidden: "
               "the CNNs are small (40 and 35 epochs, no pretraining) and the transformer's weights "
               "stay frozen, so only the logistic head is trained. The course algorithms remain the "
               "core of the project and the default of the prediction page.")


def page_clusters():
    hero("Clustering",
         "K-means never sees the labels. Here is how far unsupervised structure gets on its own.",
         ["k chosen by elbow + silhouette", "ARI", "NMI", "purity"])

    q = BUNDLE["cluster_quality"]
    cards([("Adjusted Rand index", f'{q["adjusted_rand_index"]:.3f}', "0 = random, 1 = perfect"),
           ("Normalised mutual info", f'{q["normalised_mutual_info"]:.3f}', "shared information"),
           ("Purity", f'{q["purity"]:.3f}', "majority class per cluster"),
           ("clusters", "10", "same as the number of classes")])

    st.plotly_chart(pca_figure(colour_by="cluster"), use_container_width=True)

    cc_path = PROJECT_ROOT / "results" / "cluster_vs_class.csv"
    if cc_path.is_file():
        cc = pd.read_csv(cc_path, index_col=0)
        st.plotly_chart(px.imshow(cc.values, x=list(cc.columns), y=[f"cluster {i}" for i in cc.index],
                                  text_auto=True, aspect="auto", color_continuous_scale="Tealgrn",
                                  labels={"x": "true class", "y": ""}, height=420),
                        use_container_width=True)
    st.caption("Each cluster mixes several classes: the acoustic structure is real, but it does "
               "not line up one-to-one with the ten labels. That is the honest result of "
               "unsupervised learning here.")


def page_about():
    hero("About the project",
         "Pattern Recognition - course project PR-2026 - ESC-10 environmental sound recognition.",
         ["Python", "scikit-learn", "librosa", "Streamlit", "GitHub-ready"])

    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("#### Team")
        names = ["مازن محمد علي", "انس محمد ابراهيم", "عبدالرحمن سامي عبداللطيف",
                 "يوسف هاني محمد", "شادي ابراهيم عطاالله", "عبدالله هيثم مصطفى",
                 "علي سيد محمد", "علي ناجي علي", "يوسف محمد رضا", "عمرو عبدالله عبدالتواب"]
        st.markdown('<div class="card"><div class="team">'
                    + "".join(f"<span>{n}</span>" for n in names) + "</div></div>",
                    unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="card"><div class="label">supervision</div>'
                    '<div style="margin-top:8px;color:#E9EDF9;font-size:1.05rem">'
                    'Supervisor: <b>Dr. Mina</b><br/>Teaching assistant: <b>Dr. Marco</b></div></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown("#### What the system does")
        st.markdown("""
Ten classes of environmental sound - chainsaw, clock tick, crackling fire, crying baby, dog,
helicopter, rain, rooster, sea waves, sneezing - recognised from **176 hand-crafted features**
computed directly from the waveform.

* **K-Nearest Neighbours** and **Support Vector Machine**: the two classifiers required by the course
* **K-means**: the required clustering algorithm
* five extra classifiers for the comparison: Logistic Regression, Decision Tree, Random Forest,
  Gaussian Naive Bayes, Multi-Layer Perceptron

No pretrained model is used in the course algorithms: every model on the prediction and comparison
pages is trained from scratch on the 400 clips. The **Deep learning** page is a separate addition
that shows CNNs trained from scratch plus one transfer-learned model, clearly marked as extra.
""")
        st.markdown("#### The two features we invented")
        st.markdown("""
**1. Robustness stress test** - every prediction is repeated on eight degraded versions of the
clip (noise at 20/10/0 dB SNR, low-pass at 2 kHz and 1 kHz, a gain change, a time shift) and the
stability score says how often the answer survives.

**2. Nearest-neighbour evidence + reliability score** - each answer shows the five closest
training clips, and three signals are blended into a 0-100 trust score:

`score = 100 x (0.45 x probability + 0.35 x neighbour agreement + 0.20 x (1 - novelty))`

Below 50 the system answers "unsure" instead of guessing.
""")

    st.markdown("#### How to run it")
    st.code("""pip install -r requirements.txt
python -m src.pipeline          # trains the models, writes artifacts/
streamlit run app/streamlit_app.py""", language="bash")
    st.markdown("""
The dataset is **ESC-10** from https://github.com/karolpiczak/ESC-50 - the `esc10` column of the
official metadata. Put the 400 audio files in `data/audio/`, or point the `ESC10_AUDIO_DIR`
environment variable at them. Ten small demo clips are bundled in `data/demo_samples/` so the
dashboard works without the full download.
""")
    st.markdown("#### Measured results")
    st.dataframe(METRICS[["model", "accuracy_mean", "f1_macro_mean"]].round(3),
                 hide_index=True, use_container_width=True)
    st.caption(BUNDLE["recommendation_reason"])


# --------------------------------------------------------------------- main
page = st.query_params.get("page", PAGES[0])
if page not in PAGES:
    page = PAGES[0]

st.sidebar.markdown("### 🎧 ESC-10 Sound Lab")
choice = st.sidebar.radio("Page", PAGES, index=PAGES.index(page))
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Recommended model**\n\n{SHORT.get(BUNDLE['recommended_model'])}")
st.sidebar.caption(BUNDLE["recommendation_reason"])
st.sidebar.markdown("---")
st.sidebar.caption("Pattern Recognition · PR-2026\n\n176 hand-crafted features · KNN / SVM / "
                   "K-means · 5 official folds · deep learning on its own page")

{"Predict a sound": page_predict, "Batch prediction": page_batch, "Data analysis": page_data,
 "Model comparison": page_models, "Deep learning": page_deep, "Clustering": page_clusters,
 "About": page_about}[choice]()
