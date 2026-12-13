"""Build report/report.html from the measured results, then print it to PDF.

Run from the project root:

    python scripts/make_report.py            # writes report/report.html
    google-chrome --headless --print-to-pdf=report/report.pdf report/report.html
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

metrics = pd.read_csv(RESULTS / "metrics_summary.csv")
tuning = pd.read_csv(RESULTS / "tuning_summary.csv")
quality = json.loads((RESULTS / "cluster_quality.json").read_text())
deep = pd.read_csv(RESULTS / "deep_metrics.csv")

import sys
sys.path.insert(0, str(ROOT))
from src.deep import AST_CAVEAT  # noqa: E402  (the caveat lives in one place only)

DEEP_SHORT = {"Small CNN": "Small CNN, log-mel",
              "Deeper CNN + augmentation": "Deeper CNN + augmentation",
              "AST transfer (frozen)": "AST transfer learning (frozen)"}
deep_rows = "\n".join(
    f"<tr><td>{DEEP_SHORT.get(r['model'], r['model'])}</td>"
    f"<td>{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}</td>"
    f"<td>{r['f1_macro_mean']:.3f}</td>"
    f"<td>{int(r['parameters']):,}</td></tr>"
    for _, r in deep.iterrows())
best_deep = deep.sort_values("accuracy_mean", ascending=False).iloc[0]

SHORT = {"Support Vector Machine (RBF)": "SVM (RBF)",
         "K-Nearest Neighbours (k=5)": "KNN (k=5)",
         "Random Forest (300 trees)": "Random Forest",
         "Multi-Layer Perceptron": "MLP",
         "Gaussian Naive Bayes": "Gaussian NB",
         "Logistic Regression": "Logistic Regression",
         "Decision Tree": "Decision Tree"}

best = metrics.iloc[0]
knn_tuned = tuning.set_index("model").loc["K-Nearest Neighbours"]
svm_tuned = tuning.set_index("model").loc["Support Vector Machine"]
knn_base = metrics.set_index("model").loc["K-Nearest Neighbours (k=5)"]

rows = "\n".join(
    f"<tr{' class=best' if i == 0 else ''}><td>{SHORT.get(r['model'], r['model'])}</td>"
    f"<td>{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}</td>"
    f"<td>{r['precision_macro_mean']:.3f}</td><td>{r['recall_macro_mean']:.3f}</td>"
    f"<td>{r['f1_macro_mean']:.3f} ± {r['f1_macro_std']:.3f}</td></tr>"
    for i, (_, r) in enumerate(metrics.iterrows()))

TEAM = ["مازن محمد علي", "انس محمد ابراهيم", "عبدالرحمن سامي عبداللطيف", "يوسف هاني محمد",
        "شادي ابراهيم عطاالله", "عبدالله هيثم مصطفى", "علي سيد محمد", "علي ناجي علي",
        "يوسف محمد رضا", "عمرو عبدالله عبدالتواب"]
team_html = " · ".join(TEAM)

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<style>
  @page {{ size: A4; margin: 10mm 11mm 9mm 11mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; font-size: 7.9pt;
          color: #1b1f2a; line-height: 1.26; margin: 0; }}
  h1 {{ font-size: 13.5pt; margin: 0 0 1.2mm 0; color: #2b2350; letter-spacing: -0.2px; }}
  h2 {{ font-size: 9.4pt; margin: 2.6mm 0 1.1mm 0; color: #2b2350;
        border-bottom: 1px solid #d7d9e6; padding-bottom: 0.8mm; }}
  p {{ margin: 0 0 1.3mm 0; }}
  ul {{ margin: 0 0 1.8mm 0; padding-left: 4.2mm; }}
  li {{ margin-bottom: 0.7mm; }}
  .sub {{ color: #5b6076; font-size: 8.4pt; }}
  .team {{ direction: rtl; text-align: right; font-size: 8.4pt; color: #2b2350;
           margin: 1mm 0 0 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.7pt; margin: 0.8mm 0 1.4mm 0; }}
  th, td {{ text-align: left; padding: 0.7mm 1.4mm; border-bottom: 1px solid #e3e5ee; }}
  th {{ background: #f1f0fa; color: #2b2350; font-weight: 600; }}
  tr.best td {{ background: #f7f4ff; font-weight: 600; }}
  .figs {{ display: flex; gap: 3mm; margin: 0.8mm 0 1.2mm 0; }}
  .figs figure {{ margin: 0; flex: 1; }}
  .figs img {{ width: 100%; max-height: 62mm; object-fit: contain; border: 1px solid #e3e5ee; border-radius: 2px; }}
  figcaption {{ font-size: 7.1pt; color: #5b6076; margin-top: 0.8mm; }}
  .wide {{ text-align: center; }} .wide img {{ width: 92%; border: 1px solid #e3e5ee; }}
  .kpi {{ display: flex; gap: 2.4mm; margin: 0.8mm 0 1.6mm 0; }}
  .kpi div {{ flex: 1; background: #f6f5fc; border: 1px solid #e3e0f5; border-radius: 3px;
              padding: 1.2mm 1.8mm; }}
  .kpi b {{ display: block; font-size: 10.5pt; color: #2b2350; }}
  .kpi span {{ font-size: 7pt; color: #5b6076; }}
  .two {{ display: flex; gap: 5mm; }}
  .two > div {{ flex: 1; }}
  code {{ background: #f1f0fa; padding: 0.2mm 1mm; border-radius: 2px; font-size: 7.9pt; }}
  .small {{ font-size: 7.2pt; color: #4a4f63; }}
  .page-break {{ page-break-before: always; }}
</style></head>
<body>

<h1>Environmental Sound Recognition on ESC-10 with Classical Pattern Recognition</h1>
<div class="sub">Pattern Recognition — course project PR-2026 · Dataset: ESC-10 (ESC-50, Piczak 2015) ·
Code: <code>esc10_pattern_recognition/</code></div>
<div class="team">{team_html}</div>
<div class="sub">Supervisor: Dr. Mina · Teaching assistant: Dr. Marco</div>

<h2>1. Problem and dataset</h2>
<p>The project builds a complete recognition system for environmental sounds: given a 5-second
recording, decide which of ten sound classes it belongs to (chainsaw, clock tick, crackling fire,
crying baby, dog, helicopter, rain, rooster, sea waves, sneezing) and, separately, which cluster it
falls into. <b>ESC-10</b> contains 400 clips of exactly 5 seconds, 40 per class, and ships with
<b>five official folds</b> of 80 clips that we reuse for every experiment so the results are
comparable with published work on the same data.</p>
<p><b>Cleaning.</b> Every file is verified before training: it opens, it is exactly 5 s, it is not
silent, it is not a duplicate, and its label exists. All 400 clips pass. Audio is converted to mono
at 22.05 kHz, cropped or padded to 5 s, and peak-normalised, so recording level cannot be used as a
shortcut by the model.</p>

<h2>2. Method</h2>
<div class="two">
<div>
<p><b>Features (176 per clip, no pretrained network).</b> Computed from the waveform with classical
signal processing: 40 log-mel band means and standard deviations (the average spectrum), 20 MFCC
means and standard deviations (spectral envelope), 20 delta-MFCC means and standard deviations (how
the timbre moves), six spectral descriptors with their standard deviations (centroid, bandwidth,
roll-off, flatness, zero-crossing rate, RMS), spectral flux, silence fraction and loudness.</p>
<p><b>Classifiers.</b> K-Nearest Neighbours and Support Vector Machine (RBF) are the two algorithms
required by the course; Logistic Regression, Decision Tree, Random Forest, Gaussian Naive Bayes and a
Multi-Layer Perceptron complete the comparison. <b>K-means</b> provides the unsupervised view.
Every model is a scikit-learn <code>Pipeline</code> whose <code>StandardScaler</code> is fitted
<em>inside each training fold</em>, so no test statistic leaks into training.</p>
</div>
<div>
<p><b>Protocol.</b> For each of the five official folds we train on four folds and test on the
fifth, so every clip is predicted exactly once by a model that never saw it. We report the mean and
standard deviation across folds of accuracy, macro precision, macro recall, macro F1 and weighted
F1, plus out-of-fold confusion matrices and per-class reports.</p>
<p><b>Tuning.</b> Hyper-parameters are searched with <b>nested</b> cross-validation: a 3-fold grid
search runs inside each training fold only, and the selected model is scored once on the held-out
fold. The reported tuned score is therefore not optimistic.</p>
<p><b>Clustering.</b> K-means is fitted on the standardised features, <code>k</code> chosen with the
elbow curve and the silhouette score, and compared with the true classes using the Adjusted Rand
Index, Normalised Mutual Information and purity.</p>
</div>
</div>

<h2>3. Results</h2>
<div class="kpi">
  <div><b>{best['accuracy_mean']*100:.1f}%</b><span>best accuracy (SVM, RBF)</span></div>
  <div><b>{best['f1_macro_mean']:.3f}</b><span>best macro F1</span></div>
  <div><b>±{best['accuracy_std']*100:.1f}%</b><span>fold-to-fold spread</span></div>
  <div><b>{quality['adjusted_rand_index']:.2f}</b><span>K-means ARI</span></div>
  <div><b>0.94</b><span>precision of auto-accepted answers</span></div>
  <div><b>{best_deep['accuracy_mean']*100:.1f}%</b><span>best deep model (appendix)</span></div>
</div>
<table>
<tr><th>Model</th><th>Accuracy</th><th>Macro precision</th><th>Macro recall</th><th>Macro F1</th></tr>
{rows}
</table>
<p class="small">Mean ± standard deviation over the five official folds. The SVM is the best model
before and after tuning; nested tuning moves KNN from {knn_base['f1_macro_mean']:.3f} to
{knn_tuned['f1_macro_mean']:.3f} macro F1 and SVM from {best['f1_macro_mean']:.3f} to
{svm_tuned['f1_macro_mean']:.3f}, which shows that most of the gain comes from the model and the
features rather than from the grid search.</p>

<div class="figs">
  <figure><img src="{FIG/'04_model_comparison.jpg'}">
    <figcaption>Accuracy and macro F1 per model, with the fold standard deviation as error bars.</figcaption></figure>
  <figure><img src="{FIG/'06_confusion_matrices.jpg'}">
    <figcaption>Out-of-fold confusion matrices of the three strongest models. Confusions are
    concentrated between acoustically similar classes (rain / sea waves, rooster / crying baby).</figcaption></figure>
</div>

<h2>4. Clustering</h2>
<p>K-means with k = 10 reaches Adjusted Rand Index <b>{quality['adjusted_rand_index']:.3f}</b>,
NMI <b>{quality['normalised_mutual_info']:.3f}</b> and purity <b>{quality['purity']:.3f}</b>. The
clusters recover clear groups (helicopter, chainsaw, dog) but split the noisy classes such as rain
and sea waves across several clusters. That is the honest result: the acoustic structure is real,
but it does not line up one-to-one with the ten labels, which is exactly why a supervised classifier
is needed on top.</p>


<h2>5. Beyond the course algorithms: deep learning</h2>
<p>Section 15 of the notebook adds the deep-learning work the team wanted on top of the algorithms
above. Nothing about the comparison changes: the same 400 clips, the same five official folds and
the same 5 s signal, so these numbers sit next to the table in section 3 without adjustment. A small
CNN and a deeper augmented CNN are trained from scratch on the 64 × 128 log-mel image, and transfer
learning uses a pretrained Audio Spectrogram Transformer as a frozen feature extractor with a
logistic regression on top of its 768-number embedding. The course algorithms remain the core of the
project and the default of the dashboard.</p>
<table>
<tr><th>Deep model (section 15)</th><th>Accuracy</th><th>Macro F1</th><th>Parameters</th></tr>
{deep_rows}
</table>
<div class="figs">
  <figure><img src="{FIG/'15_deep_model_comparison.jpg'}">
    <figcaption>Deep models on the same five folds, with the fold standard deviation as error bars.</figcaption></figure>
</div>
<p class="small"><b>The transfer-learning row must be read with this caveat.</b> {AST_CAVEAT}</p>

<h2>6. Interactive dashboard</h2>
<p>A Streamlit application (<code>app/streamlit_app.py</code>, seven pages) turns the models into a
usable system: upload a recording or pick one of the bundled clips, and the app returns the
classification with its confidence, the K-means cluster, the class probabilities, the neighbour
evidence, the robustness stress test and what all seven models say about the same clip. It also
offers batch prediction with CSV export, the data analysis, the full model comparison with
confusion matrices, the deep-learning page with its caveat printed on screen, and the clustering
analysis.</p>
<div class="wide"><img src="{ROOT/'screenshots'/'dashboard_predict_wide.jpg'}"></div>
<p class="small">The prediction page: a chainsaw clip classified with 88 % confidence, cluster #5,
reliability 84/100, stability 71 %, and the five nearest training clips as evidence.</p>

<h2>7. Two features we invented</h2>
<p><b>1. Robustness stress test.</b> A single accuracy number hides how fragile a classifier is.
Every prediction is repeated on eight degraded copies of the clip: added noise at 20, 10 and 0 dB
SNR, low-pass filtering at 2 kHz and 1 kHz, a −12 dB gain change and a 0.5 s time shift. The
<em>stability</em> score is the share of degradations that keep the clean prediction (mean 0.50 over
12 clips, and 1.00 for the gain change, which the peak-normalised features are invariant to). It
tells the user whether an answer can be trusted on a real recording rather than a clean benchmark
file.</p>
<p><b>2. Nearest-neighbour evidence and a reliability score.</b> Every answer comes with the five
closest training clips (labels and distances), which is literally the KNN decision and independent
evidence for any other model. Three signals are blended into one 0–100 score:
<code>100 × (0.45 × probability + 0.35 × neighbour agreement + 0.20 × (1 − novelty))</code>, where
agreement is distance-weighted and novelty measures how far the clip sits from the training data.
On the held-out fold the score is meaningful: the 35 clips it accepts are <b>94.3 %</b> correct, the
23 it sends for review <b>91.3 %</b>, and the 22 it marks as unsure only <b>63.6 %</b>. Below 50 the
system answers “unsure” instead of guessing, which is the right behaviour for an unknown sound.</p>

<h2>8. Bonus items delivered</h2>
<p class="small">Hyper-parameter optimisation (nested CV) · feature selection (mutual information) ·
PCA and dimensionality reduction · explainable output (permutation importance, neighbour evidence) ·
advanced and interactive visualisation (17 figures, Plotly) · seven algorithms compared ·
professional seven-page dashboard · automatic model recommendation · real-time prediction on upload ·
batch prediction of many files · export of results as CSV and Markdown · Dockerfile for deployment ·
unknown-sound detection through the novelty and reliability score.</p>

<h2>9. Conclusion and limitations</h2>
<p>With hand-crafted features and classical algorithms the system reaches <b>{best['accuracy_mean']*100:.1f} %</b>
accuracy on the five official folds, at the level reported in the literature for ESC-10 with
mel/MFCC features, and the comparison shows which part of that comes from the model and which from
the features. The limitations are stated openly: 400 clips is a small dataset, the fold-to-fold
spread is about ±3.6 %, the classifier confuses acoustically similar classes, and global spectral
statistics lose the temporal detail that a sequence model would keep. The deep-learning
section (a small CNN, a deeper augmented CNN and a transfer-learned Audio Spectrogram Transformer)
is an addition rather than a replacement, and its best score is an upper bound: the pretrained
transformer already knows these ten sounds, so it measures the coverage of AudioSet as much as the
model.</p>

<p class="small"><b>References.</b> K. J. Piczak, <i>ESC: Dataset for Environmental Sound
Classification</i>, ACM Multimedia 2015 · F. Pedregosa et al., <i>Scikit-learn: Machine Learning in
Python</i>, JMLR 12, 2011 · B. McFee et al., <i>librosa: Audio and Music Signal Analysis in
Python</i>, SciPy 2015.</p>

</body></html>"""

out = ROOT / "report" / "report.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html, encoding="utf-8")
print("wrote", out)
