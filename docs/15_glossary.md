# 15. Glossary

| Term | Plain-English meaning |
| --- | --- |
| **IDS** | Intrusion Detection System — software that watches network or host activity and flags attacks. |
| **Flow** | A summary of one network conversation (same endpoints/ports/protocol over a period): duration, packet and byte counts, timings, flags. |
| **CICIDS2017** | Public labelled flow dataset from the Canadian Institute for Cybersecurity (UNB), five days of benign + attack traffic. |
| **CICIoT2023** | A later CIC dataset of IoT traffic; optional here and not downloaded. |
| **CICFlowMeter** | The tool that turns packet captures into the flow features used by CICIDS2017. |
| **Tier 1** | The fast classical model (Random Forest / XGBoost / MLP) that scores every flow. |
| **Tier 2** | The slow path for uncertain flows: SHAP + retrieval + local LLM + validation. |
| **Cascade** | A chain of models where cheap ones handle easy cases and pass hard ones on. |
| **Escalation** | Sending a flow from Tier 1 to Tier 2. |
| **Escalation rate** | Share of flows escalated; the target band here is 5–15 %. |
| **Confidence gate** | The rule deciding escalation: low top probability **or** high entropy. |
| **Top-1 / max probability** | The highest class probability for a flow. |
| **Entropy** | How spread out a probability distribution is; 0 = certain, higher = unsure. |
| **Calibration** | Adjusting scores so a stated 80 % confidence is right about 80 % of the time. |
| **Isotonic regression** | Calibration method that fits a monotone step function. |
| **Platt / sigmoid scaling** | Calibration method that fits a logistic curve. |
| **ECE** | Expected Calibration Error — average gap between confidence and accuracy across bins. |
| **Brier score** | Mean squared error of the probability vector vs the true one-hot label. |
| **Log loss** | Penalty that grows sharply for confident wrong predictions. |
| **Error-capture rate** | Share of Tier-1 mistakes that the gate escalated. |
| **Random Forest** | Many decision trees voting together. |
| **XGBoost** | Gradient-boosted decision trees, built one after another to fix previous errors. |
| **MLP** | Multi-Layer Perceptron — a small feed-forward neural network. |
| **Optuna / TPE** | Library / algorithm for automatic hyper-parameter search. |
| **Hyper-parameter** | A model setting chosen before training (e.g. number of trees). |
| **Macro-F1** | F1 averaged equally over classes, so rare attack classes count as much as common ones. |
| **Precision / Recall** | Of flagged flows, how many were real attacks / of real attacks, how many were flagged. |
| **p95 latency** | The time under which 95 % of single-flow predictions finish. |
| **Stratified split** | Splitting so each class keeps the same proportion in every split. |
| **Data leakage** | Information from evaluation data sneaking into training, making results look better than they are. |
| **Zero-day (simulated)** | Attack classes completely removed from training to test behaviour on unseen attacks. |
| **Class weights** | Making rare classes count more in the training loss instead of duplicating rows. |
| **Shortcut learning** | A model learning an artefact (e.g. a port number) instead of real attack behaviour. |
| **SHAP** | SHapley Additive exPlanations — per-feature contributions to one prediction. |
| **Tree SHAP** | Fast exact SHAP for tree models. |
| **MITRE ATT&CK** | A public knowledge base of adversary tactics and techniques, each with an ID of the form `T####` or `T####.###`. |
| **Technique / sub-technique** | An ATT&CK behaviour (`T####`) or a more specific variant (`T####.###`). |
| **STIX** | The JSON format MITRE publishes ATT&CK in. |
| **CVE** | Common Vulnerabilities and Exposures — public IDs for specific software vulnerabilities. |
| **RAG** | Retrieval-Augmented Generation — retrieve reference text and give it to the LLM. |
| **Embedding** | A vector of numbers representing the meaning of a text. |
| **FAISS** | Facebook AI Similarity Search — a library for fast vector search. |
| **BM25** | Classic keyword-based search scoring. |
| **Hybrid retrieval** | Combining dense (embedding) and keyword (BM25) scores. |
| **Recall@k / MRR** | Retrieval metrics: was a correct item in the top k / how high was the first correct item (1/rank, averaged). |
| **LLM** | Large Language Model. |
| **Open-weight / local LLM** | A model whose weights can be downloaded and run on your own machine. |
| **Ollama** | A local server for running open-weight LLMs over HTTP. |
| **Hallucination** | An LLM stating something not supported by its input (e.g. an invented technique ID). |
| **Grounding** | Requiring LLM claims to come from supplied evidence. |
| **Fallback** | The safe "Needs Human Review" answer used when Tier 2 cannot produce a valid result. |
| **OutputRecord** | The fixed 9-field per-flow result defined in `src/schema.py`. |
| **JSONL** | A file with one JSON object per line. |
| **Gate profile (`p05`, `p10`, `p15`)** | Named operating points targeting ~5 / 10 / 15 % escalation on validation. |
| **Bootstrap CI** | Confidence interval from repeatedly resampling the evaluation set. |
| **SOC** | Security Operations Centre — the team that triages alerts. |
