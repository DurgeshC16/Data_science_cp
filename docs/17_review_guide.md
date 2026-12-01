# Cascade-XID review and demonstration

## Launch on Windows

From the project folder in PowerShell, with the project dependencies installed:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/demo.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501**. The equivalent target is `make demo` (or `mingw32-make demo`). Recorded evaluation opens by default on the Flow analysis screen. The benchmark and research overview work with the published aggregate JSON files. Per-flow replay on another machine requires copying the saved local records with the owner's permission.

For live Tier 2, confirm Ollama is serving the configured model before opening Flow analysis:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
ollama ps
```

If the server is off, run `ollama serve` in a second terminal. If the configured model is missing, run `ollama pull llama3.1:8b`. Keep the existing processed validation split, fitted model, calibrator and retrieval index available. **System status** shows which components are missing. Use Recorded evaluation if generation is slow or unavailable.

## Five-minute examiner walkthrough

1. Open **Overview**. Read the four published measurements and compare the error counts captured by confidence gating versus seeded random routing. Both used the same escalation count.
2. Open **Benchmark**. Show the multiclass three-seed comparison, the served XGBoost confusion matrix and recall for the smallest classes. Show validation-row p95 latency.
3. Open **Flow analysis** and choose **Recorded evaluation**. Select the 200-flow pilot to show fallbacks, the compact-prompt validation trial to show accepted explanations, or the frozen test sample once complete. Choose **Tier 2** and inspect the analyst verdict, signed SHAP evidence where saved, retrieved passages and human-review status. Download the filtered JSON or CSV.
4. Switch to **Live inference** and choose **Validation sample**. Check **Show one direct and one escalated flow**. Leave **Explanation first** and **Compact schema-guided prompt** selected. Click **Analyze flows**. Show confidence, entropy, the Tier-1 prediction and the separately validated Tier-2 verdict. This pair demonstrates both routes and prefers a benign direct verdict and an attack-class escalation when both are available. It is an illustrative sample.
5. Open **Research evidence**. Show raw-versus-calibrated metrics, the fallback and retrieval evidence, and the unseen-class outcomes. Explain that the prompt trial used non-test rows and that human review remains part of the research protocol.

## Result interpretation

- Use the [review handout and PPT update table](../reports/review_report.md) for slide values and their scope.
- Use the [detailed research results](../reports/results.md) and [objective scorecard](16_research_objectives.md#166-traceability-objective--experiment--code--status) to answer questions about baselines, confidence intervals and missing evidence.
- The full-test routing result measures which Tier-1 errors reached Tier 2. Generated final quality and cost use their own comparisons and denominators.
- Explain the original override policy and the conservative live policy. The conservative policy preserves the Tier-1 class and shows the Tier-2 recommendation and review status separately.
- Describe this as a research prototype. CICIDS2017 capture artifacts, the small unseen-class sample and provisional retrieval labels limit external validity.

## Preflight checklist

- [ ] Open the dashboard at the loopback address and confirm the Overview shows measured cards.
- [ ] Open each workspace and check there are no red exceptions or missing figures.
- [ ] Replay a recorded Tier-2 flow and export a filtered file.
- [ ] Check Ollama in System status and run the two-flow validation walkthrough.
- [ ] Keep the Recorded evaluation tab and the review handout open before screen sharing.
- [ ] Use `make test` and `make lint` on the pushed `master` commit.
- [ ] Keep captures, private run logs, raw LLM responses, rating sheets, trained artifacts and exported records local.
- [ ] If time allows, collect the independent reviews locally and run the scoring targets.

## Independent review

Ask an independent reviewer to enter a decision, supported technique IDs, rationale with sources, and reviewer code in `reports/attack_lookup_review.csv`. The provisional retrieval queries have a separate sheet at `reports/retrieval_query_review.csv`. Complete its decision and evidence fields with cited sources. Preserve existing candidates and mark uncertain rows unapproved.

The first 1,000 flows of the frozen run provided 108 eligible escalations.
The separate deadline review export includes 50 evidence-backed cases in
`reports/private_runs/e7_review/rater_a.csv` and `rater_b.csv`. Assign one file
to each of two independent raters. Each scores correctness, clarity and
usefulness from 1 to 5 without viewing the other sheet. Preserve all other
columns. Use the [experiment rubric](13_experiments_and_evaluation.md#134-scoring-conventions-and-review)
and run `make e7-review-ratings` after both sheets are complete. These sheets
are for the fixed-prefix E7 analysis. The full-sample E7 export has its own
folder and scoring target. Keep the sheets and reviewer identities local.
