# 1. Project overview

## What is Cascade-XID?

**Cascade-XID** is a research prototype of an **intrusion detection system
(IDS)** that looks at network traffic and decides, for each connection
("flow"), whether it is normal or an attack — and, for the hard cases, explains
*why* in plain English.

The name comes from its two ideas:

- **Cascade** — the work is done in two stages ("tiers"). A cheap, fast model
  handles almost everything; only the difficult cases go to a slower, more
  expensive stage.
- **XID** — e**X**plainable **I**ntrusion **D**etection. The second stage
  produces a human-readable explanation, a MITRE ATT&CK technique and a
  recommended action, not just a label.

It is a **research prototype, not a production IDS**. Its purpose is to test
whether this design is a good trade-off between accuracy, cost and
explainability.

## The problem it tries to solve

Security teams face two competing needs:

1. **Speed and scale.** A network produces millions of flows. Every one has to
   be scored quickly and cheaply. Classical machine-learning models (Random
   Forest, XGBoost) are excellent at this: they are fast and accurate on known
   attack types, but they only output a label and a score.
2. **Understanding.** When an alert fires, an analyst needs to know *what is
   going on* and *what to do next*. Large language models (LLMs) are good at
   writing explanations, but they are slow, costly and can make things up
   ("hallucinate"). Running an LLM on every flow is impractical.

Cascade-XID combines the two: use the fast model everywhere, and spend the LLM
only where the fast model is unsure.

## The core idea in one picture

```
 every flow ──► Tier 1 (fast ML model) ──► is the model confident?
                                              │
                         yes (~85–95 %)       │        no (~5–15 %)
                    ┌─────────────────────────┴────────────────────────┐
                    ▼                                                  ▼
          Accept Tier-1 label                      Tier 2: explain the hard case
          (fast, cheap, no LLM)                    1. SHAP: which features drove the score?
                                                   2. RAG: look up matching MITRE ATT&CK text
                                                   3. Local LLM: write classification,
                                                      explanation, technique, action
                                                   4. Validate the answer (no invented IDs)
                    │                                                  │
                    └──────────────────────┬───────────────────────────┘
                                           ▼
                           One OutputRecord per flow (JSONL)
```

The 5–15 % escalation band is the project's **target**, set in
`configs/config.yaml` (`gate.target_escalation_rate_min/max`). The p10 profile
routed 9.97% of the CICIDS2017 test split. [Submission results](../reports/submission.md).

## The building blocks (in simple words)

| Block | What it does | Analogy |
| --- | --- | --- |
| **Network flow** | One summarised connection between two machines, described by duration, packets, bytes, timing and flags. The fitted pipeline uses 69 features. | One row in a phone bill: who called, how long, how much data |
| **Tier 1** | The served multiclass XGBoost outputs seven known-class probabilities. Random Forest and MLP are comparison baselines. | A fast triage nurse |
| **Calibration** | Adjusts the model's scores so that "90 % confident" really means right ~90 % of the time | Correcting a thermometer that reads too high |
| **Confidence gate** | Sends a flow to Tier 2 if the top probability is too low **or** the probabilities are too spread out (high entropy) | The nurse saying "I'm not sure, get the specialist" |
| **SHAP** | Lists the features that raised or lowered the score for the predicted class | "The temperature and heart rate were the main reasons" |
| **RAG (retrieval)** | Searches a local library of MITRE ATT&CK technique descriptions for passages matching the SHAP evidence | Looking up the symptoms in a medical textbook |
| **Local LLM** | An open-weight model (default `llama3.1:8b` via Ollama) reads the flow, the SHAP evidence and the retrieved passages and writes a structured answer | The specialist writing a report |
| **Validator** | Rejects any answer that is not valid JSON, has the wrong shape, or names an ATT&CK technique that does not exist in the local knowledge base | A supervisor checking the report |
| **OutputRecord** | The final 9-field record per flow | The patient's discharge summary |

## Why the design choices matter

- **Local, open-weight LLM.** No traffic data leaves the machine. Costs are
  compute only.
- **Calibrated thresholds, not guessed ones.** Gate thresholds are fitted on
  the validation split to hit the target escalation band.
- **Grounding.** ATT&CK identifiers in the LLM's answer must appear in the
  retrieved passages and match the local ATT&CK corpus. Validation failures
  receive bounded retries followed by a "Needs Human Review" fallback.
- **Leak-free evaluation.** Each split has one job: train fits models,
  validation tunes and sets thresholds, calibration fits the probability
  calibrator, test is only reported. This is what makes any later result
  trustworthy.
- **Zero-day simulation.** Two rare attack classes (`Other` = Heartbleed and
  `Infiltration`) are removed from training entirely, so the project can test
  whether the gate escalates attacks the model has never seen.

## The research questions

The project is built to answer these questions (the experiments are listed in
[13_experiments_and_evaluation.md](13_experiments_and_evaluation.md)):

1. Does the full cascade detect attacks at least as well as Tier 1 alone? (E1)
2. How much LLM cost/latency does gating save compared with calling the LLM on
   every flow? (E2)
3. Does **confidence-based** escalation beat **random** escalation at the same
   rate? This is the central claim. (E3)
4. Do RAG and SHAP each improve Tier-2 answers? (E4)
5. Does the gate escalate never-seen (zero-day) attacks? (E5)
6. How often is the ATT&CK technique correct? (E6)
7. Do human analysts find the explanations correct, clear and useful? (E7)

None of these has a measured answer yet — see
[14_project_status_and_roadmap.md](14_project_status_and_roadmap.md).

## Datasets

- **CICIDS2017** (Canadian Institute for Cybersecurity, University of New
  Brunswick) — the primary dataset. It is downloaded and processed locally:
  2,830,743 rows and 79 columns before cleaning (`reports/eda_cicids2017.md`).
- **CICIoT2023** — optional second dataset. Code support exists, but the data
  is **not downloaded**.

## What this project is *not*

- Not a production IDS: no live packet capture, no alerting integration.
- Not a PCAP parser: it consumes the dataset's pre-computed flow CSVs.
- Not a hosted-LLM product: no cloud API is used.
