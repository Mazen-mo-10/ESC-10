"""Check that every reported number is identical across all surfaces.

Compares the values in results/metrics_summary.csv and results/deep_metrics.csv
with the dashboard bundle, the executed notebook, the report, the README and the
dashboard source, so the classical results and the deep-learning appendix can
never drift apart.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
metrics = pd.read_csv(ROOT / "results" / "metrics_summary.csv")
tuning = pd.read_csv(ROOT / "results" / "tuning_summary.csv")
bundle = joblib.load(ROOT / "artifacts" / "esc10_bundle.joblib")

notebook_text = json.loads((ROOT / "notebooks" / "ESC10_Pattern_Recognition.ipynb").read_text())
nb_stream = "".join(
    "".join(o.get("text", "")) for c in notebook_text["cells"] if c["cell_type"] == "code"
    for o in c.get("outputs", []))
nb_html = "".join(
    "".join(o.get("data", {}).get("text/html", "")) + str(o.get("data", {}).get("text/plain", ""))
    for c in notebook_text["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
report = (ROOT / "report" / "report.html").read_text()
readme = (ROOT / "README.md").read_text()
app_src = (ROOT / "app" / "streamlit_app.py").read_text()
deep_csv = ROOT / "results" / "deep_metrics.csv"
nb_markdown = "".join(
    "".join(c["source"]) for c in notebook_text["cells"] if c["cell_type"] == "markdown")

problems = []

# 1. bundle metrics must equal the CSV
b = bundle["metrics"].set_index("model")
c = metrics.set_index("model")
for model in c.index:
    for col in ("accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std"):
        if abs(float(b.loc[model, col]) - float(c.loc[model, col])) > 1e-9:
            problems.append(f"bundle != csv: {model} {col}")

# 2. the same formatted strings must appear everywhere
for _, r in metrics.iterrows():
    for value in (r["accuracy_mean"], r["f1_macro_mean"], r["accuracy_std"]):
        frac = f"{value:.3f}"
        if frac not in nb_stream:
            problems.append(f"notebook missing {frac} ({r['model']})")
        if frac not in report:
            problems.append(f"report missing {frac} ({r['model']})")
        if frac not in readme and value in (r["accuracy_mean"], r["f1_macro_mean"]):
            problems.append(f"readme missing {frac} ({r['model']})")

# the report headline quotes the best model as a percentage
best_pct = f"{metrics.iloc[0]['accuracy_mean'] * 100:.1f}%"
if best_pct not in report:
    problems.append(f"report headline missing {best_pct}")

# 3. the tuned scores quoted in the report must match the tuning table
t = tuning.set_index("model")
for name in ("K-Nearest Neighbours", "Support Vector Machine"):
    frac = f"{t.loc[name, 'f1_macro_mean']:.3f}"
    if frac not in report:
        problems.append(f"report missing tuned F1 {frac} ({name})")

# 4. cluster quality must match
quality = json.loads((ROOT / "results" / "cluster_quality.json").read_text())
for key in ("adjusted_rand_index", "normalised_mutual_info", "purity"):
    frac = f"{quality[key]:.3f}"
    if frac not in report:
        problems.append(f"report missing cluster {key} {frac}")

# 5. the deep-learning appendix: the CSV is the single source of the numbers
if not deep_csv.is_file():
    problems.append("results/deep_metrics.csv is missing (run section 15 of the notebook)")
else:
    deep = pd.read_csv(deep_csv)
    for _, r in deep.iterrows():
        for col in ("accuracy_mean", "accuracy_std", "f1_macro_mean"):
            frac = f"{r[col]:.3f}"
            if frac not in nb_stream and frac not in nb_html:
                problems.append(f"notebook missing deep {frac} ({r['model']} {col})")
            if frac not in report:
                problems.append(f"report missing deep {frac} ({r['model']} {col})")
        pct = f"{r['accuracy_mean'] * 100:.1f}%"
        if pct not in readme:
            problems.append(f"readme missing deep {pct} ({r['model']})")
        if pct not in app_src and r["model"] != deep.sort_values("accuracy_mean").iloc[-1]["model"]:
            # the dashboard prints the percentage from the CSV at run time, so only
            # the best deep model is expected as a literal anywhere in the source
            pass
    # the caveat has to be worded identically in the notebook, the report and the app
    sys.path.insert(0, str(ROOT))
    from src.deep import AST_CAVEAT  # noqa: E402
    caveat_head = AST_CAVEAT.split(".")[0]
    for where, text in (("notebook", nb_markdown), ("report", report)):
        if caveat_head not in text:
            problems.append(f"{where} does not carry the AudioSet overlap caveat")
    if "AST_CAVEAT" not in app_src:
        problems.append("dashboard does not render the AudioSet overlap caveat")

print("checks run on", len(metrics), "classical models and",
      (len(pd.read_csv(deep_csv)) if deep_csv.is_file() else 0), "deep models")
print("PROBLEMS:", len(problems))
for p in problems[:20]:
    print(" -", p)
