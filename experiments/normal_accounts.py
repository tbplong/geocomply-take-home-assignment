"""Can performance on normal accounts be improved? (README: "What I tried that did not help")

    python -m experiments.normal_accounts

Every experiment uses the same account-grouped CV as src/train.py (5 folds x 5 seeds).
Columns of reports/experiments_normal_accounts.csv:
  pr_auc_overall / pr_auc_normal   mean over seeds (overall is empty when only normal accounts are used)
  f2_normal                        F2 on normal accounts at that experiment's threshold: the production
                                   rule (best F2 with precision >= P_MIN, picked overall), except where the
                                   experiment picks the threshold on normal accounts (best F2, no floor)
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src.features import SENSORS
from src.train import (BAD_ACCOUNT_RATE, N_FOLDS, REPORT_DIR, SEEDS, TRAIN_CSV,
                       at_threshold, load_training_data, make_model, pick_threshold)


def out_of_fold(make, X, y, groups):
    return np.array([
        cross_val_predict(make(), X, y, groups=groups, method="predict_proba",
                          cv=StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed))[:, 1]
        for seed in SEEDS
    ])


def deviation_from_own_account(X, groups, ts, columns, min_history=5):
    """z-score of each session against the SAME account's earlier sessions (causal, so a stream could compute it)."""
    d = X[columns].assign(account=groups, ts=ts).sort_values(["account", "ts"])
    out = pd.DataFrame(index=d.index)
    for c in columns:
        history = d.groupby("account")[c]
        mean = history.transform(lambda s: s.shift().expanding(min_periods=min_history).mean())
        std = history.transform(lambda s: s.shift().expanding(min_periods=min_history).std())
        out[f"z_{c}"] = (d[c] - mean) / std.replace(0, np.nan)
    return out.sort_index()


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    X, y, groups = load_training_data()
    raw = pd.read_csv(TRAIN_CSV, dtype=str)
    normal = pd.Series(y).groupby(groups).transform("mean").to_numpy() <= BAD_ACCOUNT_RATE

    deviation = deviation_from_own_account(
        X, groups, pd.to_datetime(raw["event_ts"], utc=True),
        ["log_handshake_ms", "sensor_consistency", "retry_count", "var_mean", "n_sensors", "n_perms", "log_step_ratio"])
    var_per_sensor = pd.DataFrame(
        [{f"var_{k}": v["var"] for k, v in json.loads(p).items()} for p in raw["sensor_payload"]]
    ).reindex(columns=[f"var_{s}" for s in SENSORS])
    trees = lambda: HistGradientBoostingClassifier(random_state=0)  # noqa: E731

    rows = []

    def record(name, oof, y_, normal_, threshold_on_normal=False):
        score = oof.mean(axis=0)
        threshold = (pick_threshold(y_[normal_], score[normal_], p_min=0.0) if threshold_on_normal
                     else pick_threshold(y_, score))
        rows.append({
            "experiment": name,
            "pr_auc_overall": np.nan if normal_.all() else np.mean([average_precision_score(y_, p) for p in oof]),
            "pr_auc_normal": np.mean([average_precision_score(y_[normal_], p[normal_]) for p in oof]),
            "pr_auc_normal_std": np.std([average_precision_score(y_[normal_], p[normal_]) for p in oof]),
            "f2_normal": np.mean([at_threshold(y_[normal_], p[normal_], threshold)["f2"] for p in oof]),
        })
        return score, threshold

    base_oof = out_of_fold(make_model, X, y, groups)
    base_score, base_threshold = record("current model (baseline)", base_oof, y, normal)
    record("threshold picked on normal accounts", base_oof, y, normal, threshold_on_normal=True)
    yn = y[normal]
    record("train on normal accounts only", out_of_fold(make_model, X[normal].reset_index(drop=True), yn, groups[normal]),
           yn, np.ones(len(yn), bool), threshold_on_normal=True)
    record("+ deviation from own account history", out_of_fold(make_model, X.join(deviation), y, groups), y, normal)
    record("+ variance of each sensor", out_of_fold(make_model, X.join(var_per_sensor), y, groups), y, normal)
    record("gradient boosting, same features", out_of_fold(trees, X, y, groups), y, normal)

    results = pd.DataFrame(rows).round(4)
    REPORT_DIR.mkdir(exist_ok=True)
    results.to_csv(REPORT_DIR / "experiments_normal_accounts.csv", index=False)
    print(results.to_string(index=False))

    # Why normal accounts are hard: the ranking is decent, the cases are just very rare.
    sn, ynn = base_score[normal], y[normal]
    flagged = sn >= base_threshold
    rank = pd.Series(sn).rank(pct=True)[ynn == 1]
    print(f"\nbaseline on normal accounts: ROC-AUC {roc_auc_score(ynn, sn):.3f}; "
          f"at threshold {base_threshold:.3f}: {int((flagged & (ynn == 1)).sum())} true and "
          f"{int((flagged & (ynn == 0)).sum())} false alerts (false-positive rate {(flagged & (ynn == 0)).sum() / (ynn == 0).sum():.2%}); "
          f"median suspicious session ranks in the top {1 - rank.median():.0%}")
    print(f"saved {REPORT_DIR / 'experiments_normal_accounts.csv'}")


if __name__ == "__main__":
    main()
