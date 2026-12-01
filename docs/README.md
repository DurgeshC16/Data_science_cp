# Cascade-XID documentation

These documents explain the whole project in plain language: what it does, why
each part exists, how the parts connect, how to run each step, and where the
project currently stands.

## Study guide for the Data Science presentation

Read lessons 1–4 to rehearse the problem and trace one flow. Use lessons 5–7
to prepare for questions about alternatives, results and theory. Finish with
lesson 8 to agree on the three speakers' handoffs.

| Lesson | What you should be able to explain aloud |
| --- | --- |
| [1. Problem and motivation](study/01_problem_and_motivation.md) | Why does an analyst need both a prediction and a routing decision? |
| [2. Detection approach](study/02_detection_approach.md) | What happens to a confident attack prediction and to an uncertain one? |
| [3. Implementation](study/03_implementation.md) | Which components learn offline, on which split, and which artifacts reach the demo? |
| [4. User and backend walkthrough](study/04_user_and_backend_walkthrough.md) | What code or saved evidence is behind each dashboard action? |
| [5. Stack and trade-offs](study/05_stack_and_tradeoffs.md) | Which choices were benchmarked and which were engineering decisions? |
| [6. Reading the results](study/06_reading_the_results.md) | How can a gate capture mistakes while the final detector gets worse? |
| [7. Data science theory](study/07_data_science_theory.md) | How do calibration, entropy, SHAP, retrieval and paired evaluation work? |
| [8. Three-member implementation](study/08_three_member_implementation.md) | Who owns each technique and what does each person hand to the next? |

The top-level [`README.md`](../README.md) is the short version. These pages
have the detail.

> **Start here for the "why":** [16_research_objectives.md](16_research_objectives.md)
> defines objectives O1–O8. Every phase of work must advance and must not break them.

## Suggested reading order

| # | Document | Read this if you want to know… |
| --- | --- | --- |
| 1 | [Project overview](01_project_overview.md) | What the project is, the problem it solves, and the core idea in simple words |
| 2 | [Architecture](02_architecture.md) | How the components connect, which step produces which file, and the order things run in |
| 3 | [Setup and installation](03_setup_and_installation.md) | How to get a working environment on Windows / Linux / macOS |
| 4 | [Data pipeline](04_data_pipeline.md) | How raw CICIDS2017 CSVs become clean, leak-free train/val/calibration/test splits |
| 5 | [Tier 1 models](05_tier1_models.md) | How Random Forest / XGBoost / MLP are tuned, benchmarked and chosen |
| 6 | [Calibration and the confidence gate](06_calibration_and_gate.md) | How model scores become trustworthy probabilities and how "uncertain" flows are picked |
| 7 | [Explainability and ATT&CK mapping](07_explainability_and_attack_mapping.md) | How SHAP explains a Tier-1 decision and how labels map to ATT&CK candidates |
| 8 | [Knowledge base and retrieval (RAG)](08_knowledge_base_and_retrieval.md) | How MITRE ATT&CK text is indexed with FAISS and searched |
| 9 | [Tier 2 LLM explainer](09_tier2_llm.md) | How the local LLM is prompted, validated, retried and cached |
| 10 | [Cascade, CLI and demo](10_cascade_cli_and_demo.md) | How everything is wired into one pipeline, the output record, the CLI and the Streamlit app |
| 11 | [Configuration reference](11_configuration_reference.md) | Every key in `configs/config.yaml` and what it controls |
| 12 | [Testing and quality](12_testing_and_quality.md) | What the test suite covers and the project rules every change must follow |
| 13 | [Experiments and evaluation](13_experiments_and_evaluation.md) | The planned E1–E7 experiments and what each one would prove |
| 14 | [Project status and roadmap](14_project_status_and_roadmap.md) | What is done, what is blocked, known issues and the next steps |
| 15 | [Glossary](15_glossary.md) | Short definitions of every technical term used here |
| 16 | [Research objectives](16_research_objectives.md) | **The project's primary objectives**, derived from the 15-paper literature review, with measurable success criteria |

## Other important files

| File | Purpose |
| --- | --- |
| [`AGENTS.md`](../AGENTS.md) | Binding working agreement: architecture, output contract and rules (seeds, no leakage, no fabrication…) |
| [`docs/PROGRESS.md`](PROGRESS.md) | Append-only log of every phase: what was done, decisions, measured metrics, open issues |
| [`reports/`](../reports) | Generated reports (EDA, split summary, retrieval evaluation, results status, draft report) |

## A note on numbers

Every number in these documents is copied from a generated report in
`reports/` or from `docs/PROGRESS.md`, and the source is named next to it.
If something has not been measured yet, the docs say **not measured**. This
follows rule 6 of `AGENTS.md` ("never fabricate").
