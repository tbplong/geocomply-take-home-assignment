# Session risk scoring

Scores app sessions for suspicious activity. Part 1 is the model, Part 2 the streaming pipeline, Part 3 how it is made runnable and where it was tested.

## How to run

**Install first:**
- **Docker** with Compose v2, running. On Windows and macOS that means Docker Desktop, started.
- **git** and **make**. On macOS: `xcode-select --install`. On Windows: `winget install ezwinports.make`.
- **A Unix shell** for make: Linux and macOS have one. On Windows, run every command below in **Git Bash** (installed with git) or WSL, not in PowerShell or cmd.

Python is not needed: everything runs in containers (Python 3.13.11 inside). The trained model is committed, so nothing is retrained.

**1. Get the code**

```bash
git clone https://github.com/tbplong/geocomply-take-home-assignment.git
cd geocomply-take-home-assignment
```

**2. Start the pipeline**

```bash
make run
```

The first run builds the image: it downloads the base images and Python wheels, so it needs internet access and takes 1–2 minutes. Later runs reuse them. The pipeline then replays the 4,430 sessions of `stream_sessions.csv` at 200 per second (about 25 s) and follows the logs. It works when the log ends with:

```
producer-1  | ... producer INFO done: replayed 4430 sessions from stream_sessions.csv in 22.2 s
scorer-1    | ... scorer INFO caught up: scored 4430 (alerts 247, 2 of them broken records; broken fields 8), dead letters 0, waiting in stream 0
```

Press Ctrl+C to stop following the logs. The pipeline keeps running.

**3. Check it and get the output**

```bash
make status    # expect: sessions: 4430, scores: 4430, sessions:dead: 0, pending: 0, lag: 0
make scores    # expect: wrote output/scores.csv: 4430 sessions
```

`output/scores.csv` has one row per session: `session_id`, `risk_score`, `alert` and more (see "Running it" in Part 2).

**3.1. Failure demos (optional)**

Run them while the pipeline is up. Part 2, "Failure scenarios", shows the expected output of each.

```bash
make demo-bad-record   # a record too broken to trust is alerted for review; an unreadable one goes to sessions:dead
make demo-lag          # restarts the pipeline, kills the scorer mid-replay: nothing is lost or scored twice
make demo-no-model     # a scorer whose model will not load exits; the sessions wait in Redis
```

`make demo-lag` restarts the pipeline, so a `make run` log open in another terminal ends there (exit code 143: the containers were stopped). Run `make logs` in that terminal to keep watching.

**4. Stop**

```bash
make down      # stops everything and deletes the stream data
```

**Change a setting (optional)**

Every setting has a default, so the steps above need no configuration. To change one:

```bash
cp .env.example .env    # then edit .env: it lists every variable with its default
make run                # docker compose, and so make, reads .env
```

A variable set in the shell wins over `.env`, e.g. `REPLAY_RATE=0 make run` replays as fast as possible.

**Retrain the model (optional)**

The pipeline does not need this. Needs Python 3.13 (built with 3.13.11):

```bash
python3 -m venv .venv                  # Windows: python -m venv .venv
source .venv/bin/activate              # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
python -m src.train
```

It works when it prints the cross-validation table (`pr_auc_mean 0.9174 0.1299`, threshold 0.2491) and ends with `saved .../models/model.joblib, and results.csv, coefficients.csv, evaluation.png in .../reports`. The next `make run` rebuilds the image with the new model.

`make help` lists every target, including the failure demos in Part 2. To run the tests, see Part 1.

## Part 1: Training

Built and tested with **Python 3.13.11**. Dependencies come in two fully pinned files:

- `requirements.txt`: what the pipeline and training need (pandas, numpy, scikit-learn, joblib, redis, matplotlib). The Docker image installs only this file.
- `requirements-optional.txt`: only needed to run the tests or open the notebooks (pytest, Jupyter kernel, nbconvert).
- Both are lock files generated from `requirements.in` and `requirements-optional.in`, which hold the direct dependencies. To change a version, edit the `.in` file, then rerun the `uv pip compile` command printed at the top of the lock file.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-optional.txt
python -m pytest                     # 27 tests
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

**The EDA notebook (`eda.ipynb`) has the details, decisions and evidence behind the model.** Connect it to the .venv kernel to reproduce the results.

## Repository layout

```
.
├── eda.ipynb                  EDA: every feature decision, with the evidence behind it
├── sessions_train.csv         training data
├── stream_sessions.csv        the sessions the pipeline replays
├── src/
│   ├── features.py            raw session record -> model features + data-quality flags (training and serving)
│   ├── train.py               grouped cross-validation, threshold choice, final fit, reports
│   ├── producer.py            replays stream_sessions.csv into Redis
│   ├── scorer.py              scores the stream (Part 2)
│   ├── export.py              scored output -> CSV
│   └── config.py              settings from environment variables, stream names
├── tests/
│   ├── test_features.py       parser tests, including every kind of malformed record found in the stream
│   └── test_scorer.py         scorer tests: broken records are scored, unscorable messages go to dead letters
├── experiments/
│   ├── normal_accounts.py     attempts to improve normal-account performance (none helped, see below)
│   └── raw_baseline.py        the same model on the raw columns, to measure what feature engineering adds
├── models/
│   └── model.joblib           trained model + feature list + threshold
├── reports/                   results.csv, coefficients.csv, evaluation.png, feature_check.png, experiments_*.csv
├── Dockerfile                 image of the producer and the scorer
├── docker-compose.yml         Redis + scorer + producer
├── .env.example               every setting with its default (copy to .env to change one)
├── Makefile                   run, status, scores, down and the failure demos
├── requirements.in            direct dependencies of the pipeline and training
├── requirements.txt           lock generated from requirements.in (the Docker image installs this)
├── requirements-optional.in   direct dependencies of the tests and notebooks
└── requirements-optional.txt  lock generated from requirements-optional.in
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

The full list of the 32 model inputs (31 features plus the imputer's missing flag for `sensor_consistency`) and where each comes from is in `eda.ipynb`, Section 7.

**Model:** median imputation with a missing-value indicator → standardisation → logistic regression with scikit-learn defaults and no tuning. Gradient boosting on the same features did worse on unseen accounts, especially normal ones (see "What I tried"), so I kept the simpler model.

**Bad records:** `src/features.py` never raises. A field that cannot be parsed becomes missing and is imputed with the training median, and a flag records what broke. The stream contains 8 malformed rows of 4 kinds (empty timestamp, truncated JSON, `"-"` in `retry_count`, `"N/A"` in `handshake_ms`), each breaking a single field. Imputing is safe for one model input but not for many: medians look like normal traffic, so a stripped record would get a low score and pass. The scorer therefore alerts a record with more than one imputed input for review instead of trusting its score (Part 2, "fails closed"). In the stream these are the 2 rows whose sensor payload is truncated.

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

### Did the feature engineering help?

To check, `experiments/raw_baseline.py` (`python -m experiments.raw_baseline`) trains the same model, with the same grouped CV and threshold rule, on the raw columns. It only does what the model needs to read each column:
- numbers stay as they are;
- the sensor JSON becomes one column per sensor and statistic;
- permissions and each text column become one 0/1 column per distinct value;
- the timestamp becomes seconds.

Nothing is derived or dropped, except the identifiers and the label. Results are in `reports/experiments_raw_baseline.csv`, mean ± std over 5 seeds:

| Inputs | Columns | PR-AUC overall | PR-AUC normal accounts | F2 overall | F2 normal accounts |
|---|---|---|---|---|---|
| Raw columns | 2,188 | 0.881 ± 0.009 | 0.068 ± 0.011 | 0.83 | 0.15 |
| Raw, without the `client_ua` columns | 60 | 0.905 ± 0.006 | 0.119 ± 0.007 | 0.85 | 0.16 |
| **Engineered (`src/features.py`)** | **31** | **0.917 ± 0.003** | **0.130 ± 0.007** | **0.87** | **0.19** |

- **The engineered features win on every measure, with 1/70 of the columns.** PR-AUC on normal accounts almost doubles (0.068 → 0.130), and the results vary less between seeds.
- **Most of the gain on normal accounts comes from leaving out an account fingerprint.** 2,128 of the raw columns are distinct `client_ua` strings. Each carries the app version, which only identifies accounts (see "Two facts about the data"). Removing them alone lifts normal-account PR-AUC to 0.119.
- **The derived features and the other drops do the rest:** the sensor-variance summaries, the sensor and permission counts, the log transforms, and dropping `noise_a` and the other fingerprints. PR-AUC rises from 0.905 to 0.917 overall and from 0.119 to 0.130 on normal accounts. At the alert threshold, F2 on normal accounts rises from 0.16 to 0.19.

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

## Part 2: Streaming pipeline

### Choosing the technology

The pipeline has to replay `stream_sessions.csv` as a stream, score every session, survive bad records, and run on a machine that is not mine. The scorer is stateless (Part 1), so it needs no windows or per-account state.

| Option | Strengths | Weaknesses | Needs on the grader's machine |
|---|---|---|---|
| Plain Python (file → in-process queue → JSONL) | Simplest, no services | Not a real stream: no acks, retries or lag to measure | Python |
| HTTP service (FastAPI + replay client) | Familiar request/response | Synchronous, so a slow scorer slows the producer; no queue, retries are hand-written | Python |
| **Redis Streams** + docker-compose | A real stream: consumer groups, acks, unacknowledged messages kept for retry, measurable lag. Starts in about a second, little code | Not the industry standard; data lives in memory | Docker |
| Kafka (single node, KRaft) | Industry standard, partitions, durable replay, built for scale | Heavy (JVM, ~1 GB RAM), slow to start, much configuration; overkill for 4,430 rows | Docker |
| Spark / Flink | Stateful processing, time windows, large scale | Very heavy (JDK), slow to learn and debug; their strength (state) is not needed here | Docker + JDK |

**Choice: Redis Streams with docker-compose.**
- It is the smallest option that is still a real stream, so it can show what happens to a bad record, a slow consumer and a crashed consumer.
- Docker makes it run the same on any machine (Part 3).
- Scoring is stateless, so more throughput only needs more consumers in the same group.
- At 100x the volume I would swap Redis for Kafka and keep the scoring code unchanged.

### Architecture

```mermaid
flowchart LR
    csv["stream_sessions.csv"] --> producer["producer<br/>one message per row<br/>200 rows/s"]
    producer -->|XADD| sessions[("sessions")]
    sessions -->|"XREADGROUP<br/>group 'scorers'"| scorer["scorer × N<br/>1. parse each message on its own<br/>2. model once per batch of ≤ 100<br/>3. results + acks in one transaction"]
    scorer -->|scored| scores[("scores")]
    scorer -->|"cannot be scored<br/>+ error"| dead[("sessions:dead")]
    scores -->|make scores| out["output/scores.csv"]

    classDef stream fill:#fde8e8,stroke:#d9534f,color:#000
    class sessions,scores,dead stream
```

The red cylinders are Redis streams, all in one Redis container.

| Part | File | What it does |
|---|---|---|
| producer | `src/producer.py` | Replays the CSV, one message per row. It sends the raw row and validates nothing, like a real client. |
| Redis | `docker-compose.yml` | Three streams: `sessions` (input), `scores` (output), `sessions:dead` (messages that could not be scored, with the error). Memory only, so every run starts empty. |
| scorer | `src/scorer.py` | A member of the consumer group `scorers`: each message goes to exactly one scorer. |
| export | `src/export.py` | Writes the `scores` stream to CSV. |

Each scored session has:
- `session_id`, `account_id`;
- `risk_score`, and `alert` = 1 when the score is at least the 0.249 threshold or the record is too broken to trust;
- `alert_reason`: `risk`, `broken_record` or empty;
- `flags`: the broken fields, empty when the record is clean;
- `latency_ms`: time from entering Redis to being scored;
- `model_version`: when the model was trained.

**Design decisions:**
- **One parser for training and serving.** The scorer calls the same `build_features` as `src/train.py`, so features cannot drift between the two.
- **A bad message is isolated.** A broken field is imputed and named in `flags`. A message that cannot be scored at all (not JSON, no `session_id`) goes to `sessions:dead` with the error, and the rest of its batch is scored.
- **A record too broken to trust fails closed.** Imputed medians look like normal traffic, so a record stripped of its data would get a low score and pass: a session with nothing but a `session_id` scores 0.0006. When more than one model input had to be imputed (a broken sensor payload alone removes 13, missing permissions 11), the scorer sets `alert` = 1 and `alert_reason` = `broken_record`, for review. It stays in `scores` rather than `sessions:dead`, so every session still gets a decision.
  - `sensor_consistency` is not counted, because it is missing in 4% of normal training sessions.
  - One imputed input is still left to the model, so breaking a single strong field such as `handshake_ms` can still lower a score. The flag records it; in production I would alert on accounts whose flag rate rises.
- **Micro-batches.** Measured in the container on my machine (Windows 11, Docker Desktop):
  - one model call per session: 2.6 ms, so one scorer manages at most ~380 sessions/s;
  - one call per batch of 100: 0.03 ms per session, so the model stops being the bottleneck;
  - end to end, with Redis reads and writes: one scorer clears a backlog at ~6,000 sessions/s (scenario 2).

  Absolute numbers will differ on other machines; the ~90x gap for the model call is what matters. One record cannot break the batch call, because the parser only ever produces finite numbers or NaN.
- **Results and acknowledgements in one Redis transaction.** If a scorer dies, its unacknowledged messages stay in the group and it re-reads them first on restart. No session is lost or scored twice.
- **Stateless scorer.** Nothing is kept between sessions, so more throughput only needs more scorers in the same group (scenario 4).

**How the model gets into the pipeline:**
1. `python -m src.train` writes `models/model.joblib`: the fitted pipeline, the feature list, the threshold and the scikit-learn version. The file is committed.
2. `docker build` copies it into the image next to the code, so an image always pairs a model with the parser it was trained with.
3. At startup the scorer refuses an artifact whose feature list differs from `src/features.py`, and warns if the scikit-learn version differs.
4. After retraining, `make run` rebuilds the image.

### Running it

Prerequisites are listed in "How to run" at the top.

```bash
make run
```

This builds the image (1–2 minutes the first time), starts Redis, the scorer and the replay, then follows the logs. Expect (dates trimmed):

```
scorer-1    | 05:29:27 scorer INFO model model.joblib loaded (trained 2026-12-03T14:35:46+00:00, alert threshold 0.249)
scorer-1    | 05:29:27 scorer INFO consuming sessions as scorers/276ecf14b39a
scorer-1    | 05:29:29 scorer WARNING session h_001175 scored with broken fields: ts_invalid
scorer-1    | 05:29:31 scorer INFO progress: scored 1000 (alerts 46, 0 of them broken records; broken fields 1), dead letters 0, waiting in stream 0
scorer-1    | 05:29:32 scorer WARNING session h_003290 too broken to trust its score (payload_invalid): alerted for review
...
producer-1  | 05:29:48 producer INFO done: replayed 4430 sessions from stream_sessions.csv in 22.2 s
scorer-1    | 05:29:50 scorer INFO caught up: scored 4430 (alerts 247, 2 of them broken records; broken fields 8), dead letters 0, waiting in stream 0
```

Ctrl+C stops following the logs only (make prints `Interrupt`); the pipeline keeps running. Then:

```bash
make status    # stream lengths and the consumer group
make scores    # export to output/scores.csv
make down      # stop and delete everything
```

```
sessions: 4430
scores: 4430
sessions:dead: 0
consumers: 1
pending: 0
lag: 0
```

```
session_id,account_id,risk_score,alert,alert_reason,flags,latency_ms,model_version
h_001023,acct_0029,4e-05,0,,,3,2026-12-03T14:35:46+00:00
h_003359,acct_0130,0.524283,1,risk,,3,2026-12-03T14:35:46+00:00
h_001175,acct_0017,0.998969,1,risk,ts_invalid,3,2026-12-03T14:35:46+00:00
h_003290,acct_0172,1.1e-05,1,broken_record,payload_invalid,3,2026-12-03T14:35:46+00:00
```

Settings are environment variables, read by `src/config.py`. Under Docker, set them in `.env` (copy `.env.example`) or in the shell:

| Variable | Default | Meaning |
|---|---|---|
| `REPLAY_RATE` | `200` | Sessions replayed per second; `0` = as fast as possible (`REPLAY_RATE=0 make run`) |
| `MODEL_PATH` | `models/model.joblib` | The artifact the scorer loads, relative to the project root. Under Docker it must be in `models/` when the image is built |
| `REDIS_URL` | `redis://localhost:6379/0` | Only used outside Docker. Compose always points the scorer, producer and export at its own Redis |

Redis is not published on a host port, so nothing clashes with services already running on your machine.

**Result:**
- All 4,430 sessions are scored exactly once; 247 (5.6%) raise an alert: 245 for their risk score, 2 because their record is too broken to trust.
- The 8 malformed rows are flagged. The 6 with one broken model input or a bad timestamp are scored by the model; the 2 with a truncated sensor payload are alerted for review. Nothing goes to dead letters.
- Once the scorer is running, latency on my machine is 3 ms at the median and 5 ms at p99.
- The first ~430 sessions wait 1–2 s, because the producer starts sending before the scorer has loaded the model. They queue in Redis and are not lost.

### Failure scenarios

Each scenario is one make target. Scenarios 1 and 3 need the pipeline running (`make run` first); scenario 2 restarts it.

#### 1. Bad records: `make demo-bad-record`

Sends three messages: a record with broken fields, a truncated JSON message and a message without data.

```
scorer WARNING session demo_broken_field too broken to trust its score (ts_invalid;payload_invalid;perms_invalid;numeric_invalid;ua_unparsed): alerted for review
scorer ERROR message 1796316359908-0 sent to sessions:dead: JSONDecodeError('Unterminated string starting at: line 1 column 15 (char 14)')
scorer ERROR message 1796316360190-0 sent to sessions:dead: KeyError('data')

redis-cli XREVRANGE sessions:dead + - COUNT 2       (one of the two entries)
source_id  1796316359908-0
error      JSONDecodeError('Unterminated string starting at: line 1 column 15 (char 14)')
data       {"session_id":"demo_trunc

scorer: Up 22 seconds
```

**Conclusion:**
- A record with a broken field is still scored and flagged. This one has nothing but a `session_id` and a bad `retry_count`, so instead of passing with a low score it is alerted for review.
- A message that cannot be read is kept in `sessions:dead` with its error and the original data, for inspection or replay.
- The scorer keeps running.

#### 2. The scorer crashes and falls behind: `make demo-lag`

Restarts the pipeline, kills the scorer 6 s into the replay while the producer keeps sending, then starts it again.

```
--- scorer killed, the replay goes on; sessions wait in Redis:
sessions: 2534
scores: 1185
pending: 1        (read by the scorer, never acknowledged)
lag: 1350         (not read by anyone yet)

docker compose start scorer
05:31:16.708 scorer INFO consuming sessions as scorers/b4f7d918e13c
05:31:16.897 scorer INFO progress: scored 1001 (alerts 63, 1 of them broken records; broken fields 3), dead letters 0, waiting in stream 1028
05:31:17.072 scorer INFO progress: scored 2001 (alerts 114, 2 of them broken records; broken fields 6), dead letters 0, waiting in stream 64
05:31:25.039 scorer INFO caught up: scored 3245 (alerts 191, 2 of them broken records; broken fields 7), dead letters 0, waiting in stream 0

--- replay finished: sessions == scores and lag 0 means nothing was lost or scored twice:
sessions: 4430
scores: 4430
pending: 0
lag: 0
```

**Conclusion:**
- While no scorer runs, sessions wait in Redis.
- On restart the scorer first re-reads the message it held when it was killed, then clears the backlog at ~6,000 sessions/s (1,000 in 0.18 s).
- The counts match at the end: 1,185 + 3,245 = 4,430, so nothing was lost or duplicated.

#### 3. The model will not load: `make demo-no-model`

Stops the scorer, sends one session, starts a scorer pointed at a missing model file, then brings the normal scorer back.

```
scorer CRITICAL cannot load model /app/models/missing.joblib: FileNotFoundError(2, 'No such file or directory'). Exiting; sessions stay queued in Redis.
--- the scorer exited with code 1
--- no working scorer: the new session waits (lag 1):
lag: 1
docker compose start scorer
--- working scorer back: lag 0
lag: 0
```

**Conclusion:**
- The scorer fails at startup with a clear error, instead of running without a model or with the wrong one (a model trained on a different feature list is refused the same way).
- Sessions wait in Redis and are scored once a working scorer is back.
- Compose restarts a failed scorer (`restart: on-failure`).

#### 4. More scorers: `docker compose up --build --detach --scale scorer=3` (after `make down`)

```
scorer-2  | scorer INFO caught up: scored 1845 (alerts 102, 1 of them broken records; broken fields 6), dead letters 0, waiting in stream 0
scorer-3  | scorer INFO caught up: scored 1358 (alerts 90, 0 of them broken records; broken fields 1), dead letters 0, waiting in stream 0
scorer-1  | scorer INFO caught up: scored 1227 (alerts 55, 1 of them broken records; broken fields 1), dead letters 0, waiting in stream 0
```

**Conclusion:**
- The consumer group splits the stream with no code change: 1,845 + 1,358 + 1,227 = 4,430 sessions.
- 247 alerts in total, the same as with one scorer, and every session is scored once.

### What I would add before production

The pipeline handles the failures above, but it is built for a demo. In order of priority, this is what it lacks to run unattended:

| Area | Present | Before production |
|---|---|---|
| Durability | Redis keeps everything in memory: a Redis restart loses queued and scored sessions. Streams are never trimmed. | Redis with append-only persistence on a volume and a replica; trim acknowledged entries. At 100x, Kafka. |
| Output | `scores` is a Redis stream, exported to CSV by hand. | Write scores to a database keyed by `session_id` (upsert), so a replayed message never creates a duplicate, and let alerting read from there. |
| Stuck and poison messages | A scorer re-reads its unacknowledged messages only if it restarts under the same name. A message that crashes the process would be retried forever. | `XAUTOCLAIM`, so live scorers take over messages left by a scorer that is gone; dead-letter a message after 3 deliveries. |
| Monitoring | Logs only. | Metrics for throughput, lag, dead-letter rate and p99 latency, with alerts; health checks; scale scorers on lag. |
| Drift | Flags are recorded per session, never aggregated. | Track the flag rate per field and the feature and score distributions against training. The alert rate already differs: 5.5% in the stream, 4.7% in cross-validation. |
| Feedback loop | Nothing happens after scoring. | Join confirmed labels to scores by `session_id` and `model_version`, measure real precision and recall, review the threshold with the business, retrain. |
| Model release | The model is baked into the image; a new model means a new image. | A model registry; a checksum check before loading, since a joblib file is a pickle and loading an untrusted one runs code; shadow-score a new model before switching. |
| Security | Redis has no password; it is reachable only inside the compose network. | Redis authentication and TLS, credentials from a secret store. |

## Part 3: Making it runnable

The commands are in "How to run" at the top. This section shows how each requirement is met and what testing on other machines found.

| Requirement | How it is met |
|---|---|
| Trained model in the repo | `models/model.joblib` is committed and copied into the image. Nothing is retrained to run the pipeline. |
| Makefile, documented | The targets are used in "How to run" and Part 2; `make help` lists them all. |
| Pinned dependencies | `requirements.txt` and `requirements-optional.txt` pin every package, including indirect ones (generated by `uv pip compile` from the `.in` files). Base images are pinned too: `python:3.13.11-slim`, `redis:7.4.12-alpine`. |
| Runtime and prerequisites | Python 3.13.11 inside the image, so the host needs only Docker with Compose v2, git, make and a Unix shell. Retraining needs Python 3.13 on the host. |
| No absolute paths | Every path is relative to the project root (`ROOT` in `src/config.py`). |
| No hard-coded hosts, ports or credentials | `REDIS_URL`, `MODEL_PATH` and `REPLAY_RATE` come from the environment, with defaults in `.env.example`. Inside Compose, Redis is reached by its service name, and it is not published on a host port, so nothing clashes with the host. There are no credentials. |

**Design choices:**
- **Docker for everything the pipeline runs**, so the grader's Python version and installed packages do not matter.
- **The image runs as a non-root user** and carries only the pipeline and training dependencies (790 MB). The notebooks and tests stay out.
- **Redis keeps data in memory only**, so every `make run` starts from an empty stream and gives the same counts.

**Tested on two machines:**
- **A MacBook with Apple M2** (arm64, Docker Desktop), from a fresh `git clone`, following "How to run" alone. The image built from scratch, the replay scored 4,430 of 4,430 sessions, the three failure demos gave the results shown in Part 2, and retraining reproduced the numbers in Part 1.
- **My Windows 11 machine** (x86-64, Git Bash, Docker Desktop), with the image rebuilt without cache. Same results.
- **The tests**, in a clean `python:3.13.11-slim` container with both lock files installed: 27 pass.

**What this found and fixed:**
- **The first build on the Mac failed** with `image "session-scorer:local": already exists`. Both services built the same Dockerfile under one image name, in parallel. On my machine the build cache hid the race. Fix: no shared image name, so each service tags its own image.
- **`make help` used `sed '\t'`**, which macOS sed does not understand. It now uses `awk`.
- **A Windows checkout gets CRLF line endings.** make still runs the Makefile correctly with them, so no change was needed.

**Known limits:**
- **On Windows, make needs Git Bash or WSL.** From PowerShell or cmd it uses cmd.exe, and the recipes fail.
- **`make demo-lag` relies on timing.** It kills the scorer 6 s into a 200 sessions/s replay. With `REPLAY_RATE=0` the replay ends before the kill, so the demo shows no lag.
- **The first build downloads the base images and Python wheels**, so it needs internet access and takes 1–2 minutes.

## Assumptions

Where the assignment left a choice open, I assumed:
- **File order is arrival order.** The file is sorted by `event_ts`, and the producer sends it in that order at a fixed rate (200 sessions/s by default). The real gaps between sessions (two months of traffic) are not replayed.
- **`risk_score` is the model's probability that the session is suspicious.** `alert` uses the threshold from Part 1; its precision floor of 0.5 is my choice, not a business requirement.
- **A record with one broken model input is still scored**, with the input imputed and named in `flags`, rather than rejected. A record missing more inputs is alerted for review, because its score cannot be trusted; I assumed a reviewer looks at alerts. Only a message that cannot be scored at all goes to `sessions:dead`.
- **"A scored output we can inspect"** is the Redis stream `scores`, exported to `output/scores.csv` by `make scores`.
