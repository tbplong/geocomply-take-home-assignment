"""Train the session risk model, evaluate it, pick the alert threshold and save the artifact.

    python -m src.train

Evaluation mirrors the stream: the stream holds accounts never seen in training, so
cross-validation is grouped by account (eda.ipynb, Section 2). Metrics are reported
overall and on "normal" accounts only, because 6 bad accounts make the overall number easy.

Writes models/model.joblib (what the pipeline loads) and, in reports/:
  results.csv       metrics overall and on normal accounts (mean/std over seeds)
  coefficients.csv  standardised model weights
  evaluation.png    precision-recall curves, metrics by threshold, largest weights
"""
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # write PNGs without a display (CI, containers)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT / "sessions_train.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# Precision floor for the alert threshold: at most one false alarm per real catch.
# A business choice; on this data the F2-best threshold already sits above it (precision ~0.80).
P_MIN = 0.5
SEEDS = range(5)
N_FOLDS = 5
BAD_ACCOUNT_RATE = 0.5  # accounts above this share of suspicious sessions are the "bad" ones (EDA Section 2)


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),  # broken/missing fields at serving time get the training median
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def load_training_data(path=TRAIN_CSV):
    raw = pd.read_csv(path, dtype=str)  # as text, exactly like the stream, so both go through the same parser
    X = pd.DataFrame([build_features(r)[0] for r in raw.to_dict("records")], columns=FEATURES)
    y = raw["label"].astype(int).to_numpy()
    groups = raw["account_id"].to_numpy()
    return X, y, groups


def pick_threshold(y, scores, p_min=P_MIN):
    """Threshold with the highest F2 among those with precision >= p_min."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]  # the last point (recall 0) has no threshold
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    allowed = precision >= p_min
    if not allowed.any():
        raise ValueError(f"no threshold reaches precision {p_min}")
    return float(thresholds[np.argmax(np.where(allowed, f2, -1))])


def at_threshold(y, scores, threshold):
    flagged = scores >= threshold
    tp = int((flagged & (y == 1)).sum())
    precision = tp / max(int(flagged.sum()), 1)
    recall = tp / max(int((y == 1).sum()), 1)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f2": f2, "alert_rate": float(flagged.mean())}


def evaluate(X, y, groups):
    """Account-grouped CV repeated over SEEDS. Returns the results table and what the plots need."""
    normal = pd.Series(y).groupby(groups).transform("mean").to_numpy() <= BAD_ACCOUNT_RATE
    oof = np.array([
        cross_val_predict(make_model(), X, y, groups=groups, method="predict_proba",
                          cv=StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed))[:, 1]
        for seed in SEEDS
    ])
    # Threshold picked on the seed-averaged out-of-fold score, then measured on each seed separately.
    score = oof.mean(axis=0)
    threshold = pick_threshold(y, score)

    rows = []
    for scope, mask in [("overall", np.ones(len(y), bool)), ("normal_accounts", normal)]:
        row = {"scope": scope, "sessions": int(mask.sum()), "suspicious": int(y[mask].sum()),
               "no_skill_pr_auc": y[mask].mean(), "threshold": threshold}
        runs = {"pr_auc": [average_precision_score(y[mask], p[mask]) for p in oof]}
        per_seed = [at_threshold(y[mask], p[mask], threshold) for p in oof]
        runs |= {k: [m[k] for m in per_seed] for k in per_seed[0]}
        for k, values in runs.items():
            row[f"{k}_mean"], row[f"{k}_std"] = np.mean(values), np.std(values)
        rows.append(row)
    return pd.DataFrame(rows).round(4), score, normal, threshold


def plot_evaluation(y, score, normal, threshold, coefs, path):
    fig, (ax_pr, ax_thr, ax_coef) = plt.subplots(1, 3, figsize=(18, 4.8))

    for mask, label, color in [(np.ones(len(y), bool), "overall", "tab:blue"), (normal, "normal accounts", "tab:orange")]:
        precision, recall, _ = precision_recall_curve(y[mask], score[mask])
        ax_pr.plot(recall, precision, color=color, label=f"{label} (PR-AUC {average_precision_score(y[mask], score[mask]):.2f})")
        ax_pr.axhline(y[mask].mean(), color=color, ls=":", lw=1)
        m = at_threshold(y[mask], score[mask], threshold)
        ax_pr.scatter(m["recall"], m["precision"], color=color, zorder=3, s=40)
    ax_pr.set(xlabel="recall", ylabel="precision", ylim=(0, 1.02),
              title="Precision-recall, out-of-fold\n(dots = chosen threshold, dotted = no skill)")
    ax_pr.legend(fontsize=8)

    precision, recall, thresholds = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]
    # Colours distinct from the first panel, where blue/orange mean overall/normal accounts.
    ax_thr.plot(thresholds, precision, color="tab:purple", label="precision")
    ax_thr.plot(thresholds, recall, color="tab:brown", label="recall")
    ax_thr.plot(thresholds, 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12), color="tab:green", label="F2", lw=2)
    ax_thr.axvline(threshold, color="black", ls="--", lw=1, label=f"chosen threshold {threshold:.2f}")
    ax_thr.axhline(P_MIN, color="grey", ls=":", lw=1, label=f"precision floor P_min {P_MIN}")
    ax_thr.set(xlabel="threshold on risk score", ylim=(0, 1.02), title="Overall metrics by threshold\n(highest F2 above the precision floor)")
    ax_thr.legend(fontsize=8)

    top = coefs.head(15)[::-1]
    ax_coef.barh(top.index, top.values, color=["tab:red" if v > 0 else "tab:green" for v in top.values])
    ax_coef.axvline(0, color="grey", lw=0.8)
    ax_coef.set(xlabel="standardised coefficient", title="Largest model weights\n(red = raises risk, green = lowers it)")
    ax_coef.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    X, y, groups = load_training_data()
    results, score, normal, threshold = evaluate(X, y, groups)

    model = make_model().fit(X, y)
    coefs = pd.Series(model[-1].coef_[0], index=model[:-1].get_feature_names_out()).sort_values(key=abs, ascending=False)

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "model": model,
        "features": FEATURES,
        "threshold": threshold,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, MODEL_DIR / "model.joblib")
    results.to_csv(REPORT_DIR / "results.csv", index=False)
    coefs.round(4).rename_axis("feature").rename("standardised_coefficient").to_csv(REPORT_DIR / "coefficients.csv")
    plot_evaluation(y, score, normal, threshold, coefs, REPORT_DIR / "evaluation.png")

    print(f"CV: StratifiedGroupKFold({N_FOLDS}) by account_id, {len(SEEDS)} seeds; "
          f"threshold {threshold:.3f} = best F2 with precision >= {P_MIN}")
    print(results.set_index("scope").T.to_string())
    print(f"saved {MODEL_DIR / 'model.joblib'}, and results.csv, coefficients.csv, evaluation.png in {REPORT_DIR}")


if __name__ == "__main__":
    main()
