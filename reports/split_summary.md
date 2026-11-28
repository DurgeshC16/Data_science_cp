# Split summary

## Dataset: `cicids2017`

Seed `42`; fractions train/val/calibration/test = 0.6/0.1/0.1/0.2; git commit `f859cb0e829cfa8a1f18163c4de620044116870f`.

### Class counts per split

| Class | train | val | calibration | test | zeroday | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Normal` | 1257890 | 209648 | 209649 | 419297 | 0 | 2096484 |
| `Botnet/Mirai` | 1172 | 196 | 195 | 390 | 0 | 1953 |
| `BruteForce` | 5491 | 915 | 915 | 1831 | 0 | 9152 |
| `DDoS` | 76810 | 12801 | 12802 | 25603 | 0 | 128016 |
| `DoS` | 116249 | 19375 | 19375 | 38749 | 0 | 193748 |
| `Infiltration` | 0 | 0 | 0 | 0 | 36 | 36 |
| `Other` | 0 | 0 | 0 | 0 | 11 | 11 |
| `PortScan/Recon` | 54491 | 9082 | 9082 | 18164 | 0 | 90819 |
| `WebAttack` | 1286 | 214 | 214 | 429 | 0 | 2143 |
| **Total** | **1513389** | **252231** | **252232** | **504463** | **47** | 2522362 |

### Class percentages within each split

| Class | train % | val % | calibration % | test % | zeroday % |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Normal` | 83.12 | 83.12 | 83.12 | 83.12 | 0.00 |
| `Botnet/Mirai` | 0.08 | 0.08 | 0.08 | 0.08 | 0.00 |
| `BruteForce` | 0.36 | 0.36 | 0.36 | 0.36 | 0.00 |
| `DDoS` | 5.08 | 5.08 | 5.08 | 5.08 | 0.00 |
| `DoS` | 7.68 | 7.68 | 7.68 | 7.68 | 0.00 |
| `Infiltration` | 0.00 | 0.00 | 0.00 | 0.00 | 76.60 |
| `Other` | 0.00 | 0.00 | 0.00 | 0.00 | 23.40 |
| `PortScan/Recon` | 3.60 | 3.60 | 3.60 | 3.60 | 0.00 |
| `WebAttack` | 0.08 | 0.08 | 0.08 | 0.09 | 0.00 |

### Binary view

| Class | train | val | calibration | test | zeroday | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Normal` | 1257890 | 209648 | 209649 | 419297 | 0 | 2096484 |
| `Attack` | 255499 | 42583 | 42583 | 85166 | 47 | 425878 |
| **Total** | **1513389** | **252231** | **252232** | **504463** | **47** | 2522362 |

### Preprocessing

- Rows before cleaning: 2,830,743
- Exact duplicate rows removed before splitting: 308,381
- inf values replaced with NaN: 0
- Identifier columns dropped: none
- Constant columns dropped: `bwd_psh_flags`, `bwd_urg_flags`, `fwd_avg_bytes_bulk`, `fwd_avg_packets_bulk`, `fwd_avg_bulk_rate`, `bwd_avg_bytes_bulk`, `bwd_avg_packets_bulk`, `bwd_avg_bulk_rate`
- Imputation: `median` fitted on train; columns dropped for train missingness > 30%: none
- Scaling: `standard` fitted on train only (69 features)
- Class weighting: `balanced` (weights only; no resampling)

### Retained shortcut risks

- `destination_port`: retained as a feature because port choice is genuinely predictive, but it is also a dataset artefact -- attack traffic in these captures targets a handful of fixed ports. A model can learn the port instead of the behaviour. Monitoring/ablation of this feature is required before any claim of generalisation.
- `flow_id`: synthetic bookkeeping id, excluded from features.
- `protocol`, `source_port`-like columns are dropped or documented in the cleaning stats above; check the identifier drop list per dataset.
