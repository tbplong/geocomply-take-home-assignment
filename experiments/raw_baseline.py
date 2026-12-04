"""Did the feature engineering help? The same model and evaluation on the raw columns. (README: "Baseline")

    python -m experiments.raw_baseline

Both rows use the same logistic regression (src.train.make_model) and the same account-grouped CV,
threshold rule and metrics (src.train.evaluate). The raw baseline only does what the model needs to read
every column; it derives nothing and drops nothing:
  - session_id and account_id are identifiers (account_id is the CV group) and label is the target
  - numbers stay as they are (no log transform); missing values are imputed inside make_model, as for the real model
  - event_ts -> seconds since 1970
  - sensor_payload JSON -> one column per sensor and statistic (gyro_mean, gyro_var, gyro_n, ...), missing if absent
  - granted_permissions "a;b;c" -> one 0/1 column per permission
  - client_ua, connection_type, os_family, app_build_channel -> one 0/1 column per distinct value
A third row drops the client_ua columns from the raw baseline, to show how much of the gap they cause
(each raw UA string carries the app version, an account fingerprint: eda.ipynb).
Writes reports/experiments_raw_baseline.csv ("columns" counts model inputs before the imputer's missing flags).
"""
import json

import pandas as pd

from src.train import REPORT_DIR, TRAIN_CSV, evaluate, load_training_data

NOT_INPUTS = ["session_id", "account_id", "label"]
CATEGORICAL = ["client_ua", "connection_type", "os_family", "app_build_channel"]


def raw_features(raw):
    ts = pd.to_datetime(raw["event_ts"], utc=True)
    return pd.concat([
        raw.drop(columns=NOT_INPUTS + CATEGORICAL + ["event_ts", "sensor_payload", "granted_permissions"]),
        (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().rename("event_ts"),
        pd.json_normalize([json.loads(p) for p in raw["sensor_payload"]], sep="_"),
        raw["granted_permissions"].str.get_dummies(sep=";").add_prefix("perm_"),
        pd.get_dummies(raw[CATEGORICAL], dtype=float),
    ], axis=1).astype(float)  # fails loudly if any column is still text


def main():
    raw = pd.read_csv(TRAIN_CSV)
    engineered, y, groups = load_training_data()
    assert (raw["label"].to_numpy() == y).all(), "raw and engineered rows must line up"

    baseline = raw_features(raw)
    no_ua = baseline.loc[:, ~baseline.columns.str.startswith("client_ua_")]

    tables = []
    for name, X in [("raw columns", baseline), ("raw columns without client_ua", no_ua),
                    ("engineered (src/features.py)", engineered)]:
        tables.append(evaluate(X, y, groups)[0].assign(features=name, columns=X.shape[1]))
    out = pd.concat(tables)[["features", "columns", "scope", "threshold", "pr_auc_mean", "pr_auc_std",
                             "precision_mean", "recall_mean", "f2_mean", "alert_rate_mean"]]
    out.to_csv(REPORT_DIR / "experiments_raw_baseline.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
