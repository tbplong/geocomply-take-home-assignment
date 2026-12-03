# Session risk scoring

Scores app sessions for suspicious activity. Part 1 (the model) is done. The streaming pipeline (Part 2) and the Makefile (Part 3) are in progress.

## Part 1: Training

Built and tested with **Python 3.13.11**.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
```

You do not need to retrain to use the model: the trained artifact is committed as `models/model.joblib`. Retraining overwrites that file and everything in `reports/`. When it works, it prints:

```
CV: StratifiedGroupKFold(5) by account_id, 5 seeds; threshold 0.249 = best F2 with precision >= 0.5
scope               overall  normal_accounts
pr_auc_mean          0.9174           0.1299
precision_mean       0.7906           0.1072
recall_mean          0.8916           0.2381
f2_mean              0.8694           0.1913
...
```

Read the EDA notebook for the decisions and evidence behind it. Connect it to the .venv kernel to reproduce the results.

## Repository layout

```
eda.ipynb               EDA: every feature decision, with the evidence behind it
src/features.py         raw session record -> model features + data-quality flags (used by training and serving)
src/train.py            grouped cross-validation, threshold choice, final fit, reports
tests/test_features.py  parser tests, including every kind of malformed record found in the stream
experiments/            attempts to improve normal-account performance (none helped, see below)
models/model.joblib     trained model + feature list + threshold
reports/                results.csv, coefficients.csv, evaluation.png, feature_check.png, experiments_normal_accounts.csv
```

## The model

### Two facts about the data

1. **No account in the stream file appears in training** (140 training accounts, 40 stream accounts, no overlap). So the honest question is how well the model scores *accounts it has never seen*.
2. **6 "bad" accounts hold 90% of the suspicious sessions.** About 90% of their sessions are labelled suspicious, and they are extreme on every measure, even in sessions labelled normal. On the other 134 accounts only **0.43%** of sessions are suspicious, and those sporadic cases look close to normal traffic.

The second fact creates a trap. Any column that is roughly constant within an account lets a model *recognise the 6 bad accounts* instead of learning what suspicious behaviour looks like. A random train/test split rewards this, because sessions from the same bad account land on both sides. On new accounts it is worthless.

That leads to the rule I used for every column: **keep a feature only if it shows signal outside the 6 bad accounts.** The figure shows the check. Blue is all accounts. Orange is the "normal" 134 accounts, and the shaded band is how far orange wanders by pure chance.

![Kept vs dropped features](reports/feature_check.png)

On the left, sensor variance and `retry_count` move on both lines, so they describe session behaviour. On the right, `noise_a` and the app version move only on blue: they recognise the bad accounts and nothing else.

### Feature engineering

| Raw column | What it becomes | Why |
|---|---|---|
| `sensor_payload` (JSON) | `n_sensors`; `has_<sensor>` × 8; `var_mean`, `var_max`, `var_min`; `n_total` | The strongest session-level signal in the data. **Fewer sensors** and **too-smooth readings (low variance)** both mean more suspicious, which fits emulated sensors, and both hold on normal accounts. Sensor means carry no signal, so they are not used. |
| `granted_permissions` | `n_perms` + 10 `perm_<name>` flags | The more permissions a session holds, the more likely it is suspicious. No single permission stands out. |
| `client_ua` (3 formats) | Normalised to version / OS / channel, used **only** for the `ua_unparsed` and `ua_mismatch` flags | The OS and channel always duplicate `os_family` and `app_build_channel`. Each account uses exactly one version, and the version only identifies the bad accounts. The stream's version mix is also very different (v4: 19% → 45%). |
| `event_ts` | Validated (`ts_invalid` flag), used for ordering and lag. **Not a model input** | I tested 9 time and velocity features (hour, weekday, gap since the account's last session, sessions in the last 24 h, …). Time of day only tracks when the bad accounts are active, and velocity is flat. A side benefit: the scorer needs no per-account state. |

Structured columns:

- **Kept:**
  - `sensor_consistency`, `retry_count`, `visible_network_count`, `ram_used_ratio`;
  - `handshake_ms` and `step_ratio`, log-transformed because they span 2–3 orders of magnitude;
  - a `battery_missing` flag, since a missing battery reading is more suspicious even on normal accounts.
- **Dropped:**
  - `noise_a`, `process_count`, `storage_free_ratio`: the account explains 83–94% of their variance, so they are account fingerprints;
  - `noise_b`, `noise_c`, `session_duration_s`, `scan_duration_ms`, the `battery_level` value and the three categoricals: no signal;
  - `hour_of_day`: it disagrees with `event_ts` at random.

The full list of the 32 model inputs and where each comes from is in `eda.ipynb`, Section 7.

**Model:** median imputation with a missing-value indicator → standardisation → logistic regression with scikit-learn defaults and no tuning. Gradient boosting on the same features did worse on unseen accounts, especially normal ones (see "What I tried"), so I kept the simpler model.

**Bad records:** `src/features.py` never raises. A field that cannot be parsed becomes missing and is imputed with the training median, and a flag records what broke. The stream contains 8 malformed rows of 4 kinds (missing timestamp, truncated JSON, `"-"` as a number, missing `handshake_ms`). Each breaks a single field, so all of them can still be scored.

### How I evaluated it, and why

- **Cross-validation grouped by account** (`StratifiedGroupKFold`, 5 folds), so no account is in both train and test, the same situation as the stream. A random split would be misleading here. In the EDA, putting the account-fingerprint columns back *lowers* grouped PR-AUC (0.918 → 0.889) while the random split rates them slightly *better* (0.925 → 0.928).
- **Repeated over 5 seeds** to show how much the result depends on how accounts fall into folds.
- **Reported twice: overall, and on normal accounts only.** The overall number mostly measures catching the 6 bad accounts. The normal-account number is the hard part.
- **Metrics:**
  - **PR-AUC** compares models. 4.2% of sessions are suspicious, so accuracy is meaningless: answering "normal" every time already scores 95.8%.
  - **F2 with precision and recall** measures the alert threshold. F2 counts recall double, because a missed case costs more than a false alarm.
- **Threshold:** the highest F2 among thresholds whose precision is at least **0.5** (at most one false alarm per real catch). It is chosen on out-of-fold predictions and saved inside the artifact, so the pipeline uses the same value. On this data the floor does not bind: the F2-best threshold (0.249) already has precision 0.79.

### Results

From `reports/results.csv`, mean ± std over 5 seeds:

| | Sessions | Suspicious | No-skill PR-AUC | **PR-AUC** | Precision | Recall | F2 | Alert rate |
|---|---|---|---|---|---|---|---|---|
| All accounts | 15,368 | 646 | 0.042 | **0.917 ± 0.003** | 0.79 | 0.89 | 0.87 | 4.7% |
| Normal accounts | 14,714 | 63 | 0.004 | **0.130 ± 0.007** | 0.11 | 0.24 | 0.19 | 0.95% |

![Evaluation](reports/evaluation.png)

The panels show:
- **Left:** precision-recall curves. The model separates the bad accounts almost perfectly, while on normal accounts precision falls quickly.
- **Middle:** why the threshold is 0.249. F2 peaks there, well above the precision floor.
- **Right:** the largest weights (`reports/coefficients.csv`). High handshake time, low sensor consistency, low sensor variance and many retries raise the risk.

### What to expect on new data

- **Traffic from accounts like the 6 bad ones:** roughly what the overall row shows. About 8 in 10 alerts are real, and about 9 in 10 suspicious sessions are caught.
- **Sporadic suspicious sessions in normal accounts:** much weaker. About 1 in 4 is caught, and about 1 in 10 alerts on these accounts is real. The ranking itself is decent; the cases are simply very rare (next section).
- **The stream has only 40 accounts**, so its score depends mostly on how many bad accounts it contains. Its higher average `handshake_ms` and lower `sensor_consistency` suggest it holds some. A dry run of the model over the stream flags 5.5% of sessions, against 4.7% in cross-validation.
- **The ± values understate the real uncertainty.** They come from re-shuffling the same 140 accounts. In an early run with a different scikit-learn version, one fold happened to get no bad account, and its PR-AUC collapsed to roughly the normal-account level.

### What I tried that did not help

Normal accounts are the weak spot, so I checked why and tried to improve them. The code is in `experiments/normal_accounts.py` (`python -m experiments.normal_accounts`, about 30 s), and the results are in `reports/experiments_normal_accounts.csv`.

**Why the numbers are low.** The model ranks these sessions reasonably well: ROC-AUC on normal accounts is 0.89, and the median suspicious session sits in the top 5% of scores. But only 63 of 14,714 sessions are suspicious (1 in 230). At the chosen threshold the model flags 0.84% of normal sessions by mistake, and with that many normal sessions, 0.84% is still 123 false alerts against 16 real ones. On top of that, these sporadic cases look close to normal: their median score is 0.03, against 0.96 for suspicious sessions in the bad accounts.

| Attempt | Idea | PR-AUC normal accounts | Verdict |
|---|---|---|---|
| Current model | baseline | 0.130 ± 0.007 | |
| Threshold picked on normal accounts | maybe the overall threshold is wrong for them | 0.130 (F2 0.19 → 0.19) | no gain: the best threshold is the same, 0.25 |
| Train on normal accounts only | maybe the 6 bad accounts dominate what the model learns | 0.131 ± 0.009 | no gain |
| + deviation from the account's own history | a sporadic case is unusual *for its account* (z-score against the account's earlier sessions) | 0.079 ± 0.006 | **worse**, though overall PR-AUC rises to 0.925 |
| + variance of each sensor separately | the mean/max/min summary may lose detail | 0.132 ± 0.006 | no gain |
| Gradient boosting, same features | non-linear effects | 0.075 ± 0.010 | **worse** (overall 0.901) |

None of these helps, so the limit seems to be the information in the data rather than the model or the threshold. What would help is not available here: more labelled sporadic cases (63 is very few) or raw sensor readings instead of summaries. One useful consequence for the pipeline: the only feature that needed per-account state (deviation from the account's history) does not earn its place, so **the scorer can stay stateless**.

### What I am least confident about

1. **Everything rests on 6 bad accounts.** The rule for dropping features and the headline numbers both depend on them, and the normal-account metrics rest on just 63 suspicious sessions.
2. **The permission signal has no causal explanation.** In real apps, permissions are fixed when the app is installed. Here they change from session to session (8 different counts for the median account). That looks like a property of the synthetic data, and I would not expect it to carry over to real traffic.
3. **Individual weights should not be read on their own.** `log_step_ratio` has a negative weight even though a high `step_ratio` is suspicious on its own. It is correlated 0.63 with `handshake_ms`, which carries most of that signal.
4. **Dropping time and velocity features** is right for this data, but on real traffic, velocity (bursts of sessions, sudden activity on a quiet account) is a standard fraud signal, so it is the first thing I would revisit.
5. **The precision floor of 0.5 is my choice, not a business requirement.** It does not change the threshold today.

## The pipeline (Part 2)

In progress.
