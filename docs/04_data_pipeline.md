# 4. Data pipeline: from raw CSVs to leak-free splits

Three steps turn the downloaded dataset into something a model can be trained
on: **load → EDA → preprocess**. All numbers on this page come from
`reports/eda_cicids2017.md`, `reports/split_summary.md` /
`reports/split_summary.json` and `docs/PROGRESS.md` (2026-10-20 entry).

## 4.1 What a "flow" looks like

CICIDS2017 was produced by capturing five days of traffic in a test network
(benign users plus scripted attacks) and turning the packet captures into flow
records with the CICFlowMeter tool. Each row is one bidirectional flow with ~78
numeric statistics and a `Label`, for example:

| Feature group | Examples |
| --- | --- |
| Port | `destination_port` |
| Duration & volume | `flow_duration`, `total_fwd_packets`, `total_length_of_bwd_packets` |
| Packet sizes | `fwd_packet_length_max/min/mean/std`, `packet_length_variance` |
| Rates | `flow_bytes_s`, `flow_packets_s`, `fwd_packets_s` |
| Inter-arrival times (IAT) | `flow_iat_mean`, `fwd_iat_total`, `bwd_iat_max` |
| TCP flags | `syn_flag_count`, `ack_flag_count`, `rst_flag_count` |
| Window / segments | `init_win_bytes_forward`, `min_seg_size_forward` |
| Activity / idle | `active_mean`, `idle_max` |

The `MachineLearningCVE` CSVs contain **no IP addresses, timestamps or
protocol column** — only `Destination Port` plus statistics. (The separate
`TrafficLabelling` variant does include them; it is not used.)

## 4.2 Step 1 — Load (`make load-cicids2017`, `src/data/loader.py`)

The loader reads every `*.csv` in `data/raw/cicids2017/` into one table and
fixes the dataset's known quirks:

| Quirk | Fix |
| --- | --- |
| Column names with leading spaces (`" Destination Port"`) | stripped and converted to `snake_case` |
| `Flow Bytes/s` and `Flow Packets/s` contain `±inf` for zero-duration flows | `inf` → `NaN` |
| Web-attack labels use en/em dashes or, in the downloaded archive, the Unicode replacement character `U+FFFD` | normalised to an ASCII hyphen (the `U+FFFD` fix was added on 2026-10-20 and is still uncommitted) |
| Inconsistent label casing / whitespace | upper-cased and collapsed |
| Non-UTF-8 bytes | UTF-8 with latin-1 fallback |
| The `Fwd Header Length` column appears twice | **intended** to drop the duplicate — but see the known bug below |

Output: `data/interim/cicids2017.parquet`. If the folder is empty the loader
prints download instructions and raises `DataNotFoundError` (exit 1).

`DEV_SAMPLE=N` (or `data.dev_sample`) loads a seeded random sample for quick
smoke tests; sample results are never used for decisions.

> **Known bug (found during this documentation pass).** The loader looks for
> the duplicate under the name `fwd_header_length_1`, but `normalise_columns`
> keeps the pandas suffix as `fwd_header_length.1`. The duplicate is therefore
> **not dropped**: it appears in `models/cicids2017_features.json` and the EDA
> lists `fwd_header_length` / `fwd_header_length.1` with Pearson r = 1.0000.
> Tree models are barely affected, but SHAP credit is split between two
> identical columns. The fix needs a re-run of load → preprocess → benchmark.

## 4.3 Step 2 — EDA (`make eda-cicids2017`, `src/data/eda.py`)

Writes `reports/eda_cicids2017.md` and figures in `reports/figures/`. Measured
on the full data:

| Measure | Value |
| --- | --- |
| Rows × columns | 2,830,743 × 79 |
| Columns with missing values | `flow_bytes_s`, `flow_packets_s` (2,867 each, 0.10 %) |
| Constant columns | 8 (`bwd_psh_flags`, `bwd_urg_flags` and six bulk-rate columns) |
| Exact duplicate rows | 308,381 (10.89 %) |
| Feature pairs with \|r\| > 0.95 | 65 |
| Imbalance ratio (largest / smallest raw label) | 206,645.2 |

Raw label counts (`reports/eda_cicids2017.md`, section 3):

| Raw label | Count | Raw label | Count |
| --- | ---: | --- | ---: |
| BENIGN | 2,273,097 | DOS SLOWLORIS | 5,796 |
| DOS HULK | 231,073 | DOS SLOWHTTPTEST | 5,499 |
| PORTSCAN | 158,930 | BOT | 1,966 |
| DDOS | 128,027 | WEB ATTACK - BRUTE FORCE | 1,507 |
| DOS GOLDENEYE | 10,293 | WEB ATTACK - XSS | 652 |
| FTP-PATATOR | 7,938 | INFILTRATION | 36 |
| SSH-PATATOR | 5,897 | WEB ATTACK - SQL INJECTION | 21 |
| | | HEARTBLEED | 11 |

## 4.4 Step 3 — Preprocess (`make preprocess-cicids2017`, `src/data/preprocess.py`)

The order matters; each step is designed to avoid leaking information from
evaluation data into training.

### a) Structural cleaning (whole pool, label-free, before splitting)

1. `±inf` → `NaN` (defensive repeat of the loader step).
2. **Exact duplicate rows removed** — otherwise byte-identical rows could land
   in both train and test. (The duplicate check includes the raw label column,
   so feature-identical rows with *different* labels are kept.)
3. **Identifier columns dropped** by regex (`configs/config.yaml` →
   `preprocess.identifier_patterns`: IPs, MACs, `flow_id`, timestamps, hosts…).
   For MachineLearningCVE none matched.
4. **Constant columns dropped.**

### b) Label unification (`configs/label_map.yaml`)

Raw labels from both datasets are mapped to a shared **10-class taxonomy** plus
a **binary** view. An unmapped label is an error, never a guess.

| Unified class | CICIDS2017 raw labels |
| --- | --- |
| `Normal` | BENIGN |
| `DoS` | DOS HULK, DOS GOLDENEYE, DOS SLOWLORIS, DOS SLOWHTTPTEST |
| `DDoS` | DDOS |
| `PortScan/Recon` | PORTSCAN |
| `BruteForce` | FTP-PATATOR, SSH-PATATOR |
| `WebAttack` | WEB ATTACK - BRUTE FORCE / XSS / SQL INJECTION |
| `Botnet/Mirai` | BOT |
| `Infiltration` | INFILTRATION |
| `Other` | HEARTBLEED (flagged `uncertain: true`) |
| `Spoofing` | (CICIoT2023 only) |

Binary view: `Normal` vs `Attack` (everything else).

### c) Zero-day holdout (before splitting)

Classes in `preprocess.zeroday_classes` are removed **entirely** from the
modelling data and saved to `data/processed/cicids2017_zeroday_test.parquet`
(plus a copy at `data/processed/zeroday_test.parquet`). The choice
`[Other, Infiltration]` was made from the measured counts — after cleaning they
were the two rarest unified attack classes (11 and 36 rows) — giving **47**
zero-day rows.

### d) Stratified 60 / 10 / 10 / 20 split

Stratified on the unified multiclass label with `seed: 42`. A deterministic
`flow_id` (`cicids2017-00000000`, …) is assigned after cleaning for
traceability; it is never a feature. Measured result (`reports/split_summary.md`):

| Class | train | val | calibration | test | zero-day |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 1,257,890 | 209,648 | 209,649 | 419,297 | 0 |
| DoS | 116,249 | 19,375 | 19,375 | 38,749 | 0 |
| DDoS | 76,810 | 12,801 | 12,802 | 25,603 | 0 |
| PortScan/Recon | 54,491 | 9,082 | 9,082 | 18,164 | 0 |
| BruteForce | 5,491 | 915 | 915 | 1,831 | 0 |
| WebAttack | 1,286 | 214 | 214 | 429 | 0 |
| Botnet/Mirai | 1,172 | 196 | 195 | 390 | 0 |
| Infiltration | 0 | 0 | 0 | 0 | 36 |
| Other | 0 | 0 | 0 | 0 | 11 |
| **Total** | **1,513,389** | **252,231** | **252,232** | **504,463** | **47** |

Class percentages are identical across splits (e.g. Normal 83.12 % in each),
which confirms stratification worked.

### e) Train-only feature preprocessing

Fitted on **train only**, then applied unchanged to every other split:

- columns with > 30 % missing values *in train* are dropped (none were);
- median imputation (flow features are heavy-tailed; dropping rows would delete
  whole attack classes);
- standard scaling.

Result: **70 features**. Saved as `models/cicids2017_preprocessor.joblib` and
`models/cicids2017_features.json`.

### f) Class weights (no resampling)

The data is heavily imbalanced, but rows are **never** over- or under-sampled.
Instead, "balanced" class weights are computed from train counts and handed to
the models (`models/cicids2017_class_weights.json`). For example `Normal` gets
≈ 0.17 and `Botnet/Mirai` ≈ 184.5.

## 4.5 Shortcut risks that remain

- **`destination_port`** is kept because it is predictive, but attacks in these
  captures target a few fixed ports, so a model can learn "port 21 = FTP brute
  force" instead of behaviour. An ablation without this feature is required
  before any generalisation claim — **not done yet**.
- **Rate features** (`flow_bytes_s`, `flow_packets_s`) are missing for
  zero-duration flows; their missingness is a tooling artefact.

## 4.6 Useful commands

```bash
make load-cicids2017 DEV_SAMPLE=10000        # quick smoke load
make eda-cicids2017
python -m src.data.preprocess --dataset cicids2017 --propose-zeroday   # rank rare classes
make preprocess-cicids2017
```
