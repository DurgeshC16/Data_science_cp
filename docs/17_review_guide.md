# Cascade-XID review and demonstration

## Launch on Windows

From the project folder in PowerShell, with the project dependencies installed:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/demo.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501**. The equivalent target is `make demo` (or `mingw32-make demo`). Recorded demonstration opens by default in Traffic Analysis. The benchmark and research overview work with the published aggregate JSON files. For offline replay on another machine, export a replay package and import it under Recorded demonstration. Keep the package local or share it with the owner's permission.

For live Tier 2, confirm Ollama is serving the configured model before opening Traffic Analysis:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
ollama ps
```

If the server is off, run `ollama serve` in a second terminal. If the configured model is missing, run `ollama pull llama3.1:8b`. Keep the existing processed validation split, fitted model, calibrator and retrieval index available. **System Architecture** lists local components and their availability. Use Recorded demonstration if generation is slow or unavailable.

## Five-minute examiner walkthrough

Keep the slide updates and viva answers available during the review. [PPT update guide](18_ppt_update_guide.md) · [Examiner questions](19_viva.md).

1. Open **Overview**. Switch the traffic distribution to **Attack families**, then compare the two error-capture bars. The two policies used the same escalation count.
2. In **Traffic Analysis**, choose **Recorded demonstration** and **Curated walkthrough**. The five cases use genuine results from local test and validation recordings. Select a case in the queue and click **Investigate selected flow**.
3. In **Threat Investigation**, show the direct normal and attack decisions, uncertainty, a validated explanation, and a human-review fallback. Switch the attribution and evidence tabs on an escalated case. Older recordings omit individual entropy, which is shown as not measured.
4. Open **Export** to download the selected run as JSON or CSV. The route and decision filters apply to both downloads. Use **Download replay package** to carry the visible cases, saved SHAP and retrieved passages to another machine. Import it through **Import saved JSON or JSONL** in Recorded demonstration. A standard JSON export also imports and retains the analyst record and evidence IDs.
5. Back in **Traffic Analysis**, choose **Live inference**, **Validation sample**, and **Show one direct and one escalated flow**. Click **Analyze flows**. The pair is illustrative. The default explanation-first policy preserves the Tier-1 class while showing the validated Tier-2 suggestion separately.
6. In **Research Analytics**, show the baseline comparison, normalized or raw confusion matrix, calibration curve, and completed experiment results. Use **System Architecture** to explain the gate paths and verify the local services.

## Result interpretation

- Use the [submission results](../reports/submission.md) and [slide-by-slide update guide](18_ppt_update_guide.md) for current values and their scope.
- Use the [detailed research results](../reports/results.md) and [objective scorecard](16_research_objectives.md#166-traceability-objective--experiment--code--status) to answer questions about baselines, confidence intervals and missing evidence.
- The full-test routing result measures which Tier-1 errors reached Tier 2. Generated final quality and cost use their own comparisons and denominators.
- Explain the original override policy and the conservative live policy. The conservative policy preserves the Tier-1 class and shows the Tier-2 recommendation and review status separately.
- Describe this as a research prototype. CICIDS2017 capture artifacts, the small unseen-class sample and provisional retrieval labels limit external validity.

## Preflight checklist

- [ ] Open the dashboard at the loopback address and confirm the Overview shows measured cards.
- [ ] Open each workspace and check there are no red exceptions or missing figures.
- [ ] Replay a recorded Tier-2 flow and export a filtered file.
- [ ] Check Ollama in System status and run the two-flow validation walkthrough.
- [ ] Keep the Recorded demonstration page and the [submission results](../reports/submission.md) open before screen sharing.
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
