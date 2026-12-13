"""Automatic model recommendation and the reliability score.

Two bonus items live here.

* ``recommend_model``: instead of making the student pick a classifier, the
  system ranks the measured cross-validation results and recommends one,
  with the reason written out in words.

* ``reliability_score``: a single 0-100 number that says how much the
  system trusts one prediction.  It combines the classifier probability,
  how many of the nearest training clips agree, and how far the clip sits
  from the training data (novelty).  Below the review threshold the system
  refuses to answer automatically, which is the honest behaviour for a
  sound it was never trained on.
"""
from __future__ import annotations

import pandas as pd

AUTO_ACCEPT = 70.0
REVIEW = 50.0


def recommend_model(summary: pd.DataFrame, metric: str = "f1_macro_mean") -> dict:
    """Pick the model with the best mean score, preferring the more stable one."""
    ranked = summary.sort_values([metric, f"{metric.replace('_mean', '')}_std"],
                                 ascending=[False, True]).reset_index(drop=True)
    best = ranked.iloc[0]
    runner_up = ranked.iloc[1] if len(ranked) > 1 else None
    reason = (f"{best['model']} has the highest mean macro-F1 "
              f"({best[metric]:.3f}) across the five official folds")
    if runner_up is not None:
        gap = float(best[metric] - runner_up[metric])
        reason += (f", ahead of {runner_up['model']} by {gap:.3f}"
                   + (" (a small gap, so both are reported)" if gap < 0.02 else ""))
    return {"model": str(best["model"]), "reason": reason, "table": ranked}


def reliability_score(probability: float, neighbour_agreement: float,
                      novelty: float) -> dict:
    """Blend three signals into one 0-100 trust score and a decision.

    probability           classifier confidence in the chosen class
    neighbour_agreement   share of the k nearest training clips with that label
    novelty               0 = typical clip, 1 = unlike anything in training
    """
    score = 100.0 * (0.45 * float(probability)
                     + 0.35 * float(neighbour_agreement)
                     + 0.20 * (1.0 - float(novelty)))
    score = max(0.0, min(100.0, score))
    if score >= AUTO_ACCEPT:
        decision = "accept"
    elif score >= REVIEW:
        decision = "review"
    else:
        decision = "unsure"
    return {"score": round(score, 1), "decision": decision,
            "explanation": _explain(score, probability, neighbour_agreement, novelty)}


def _explain(score: float, probability: float, agreement: float, novelty: float) -> str:
    parts = []
    parts.append(f"the classifier is {probability * 100:.0f}% confident")
    parts.append(f"{agreement * 100:.0f}% of the nearest known clips agree")
    if novelty > 0.5:
        parts.append("but this clip is far from the training data, so treat it as a new sound")
    elif novelty > 0.2:
        parts.append("the clip is somewhat unlike the training data")
    else:
        parts.append("the clip looks like a typical training example")
    if score >= AUTO_ACCEPT:
        verdict = "accepted automatically"
    elif score >= REVIEW:
        verdict = "flagged for a human check"
    else:
        verdict = "reported as unsure rather than guessed"
    return f"{'; '.join(parts)} -> {verdict}."
