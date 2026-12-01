# 4. What the analyst does and what the backend does

From the project folder in Windows PowerShell, launch the dashboard and open `http://127.0.0.1:8501`.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/demo.py --server.address 127.0.0.1 --server.port 8501
```

| Analyst action | What happens behind the screen | What to point out |
| --- | --- | --- |
| Open **Overview** | The application reads the saved benchmark, routing and reliability reports. The traffic chart sums predictions by class from the confusion matrix. | The cards name different populations. The full-test routing card and the frozen-sample fallback card have different denominators. |
| Open **Traffic Analysis → Recorded demonstration → Curated walkthrough** | The app selects saved examples from the frozen test recording and the compact-prompt validation trial. A replay package can carry cases to another machine. | Show a direct Normal flow, a detected attack, an uncertain flow, an accepted explanation and a fallback. The accepted example comes from validation. These five selected cases illustrate behavior. |
| Open **System Architecture** | The health panel checks for local artifacts, the Ollama server and the configured model tag. | The local fitted model, calibrator, preprocessor and retrieval artifacts support live analysis. A saved replay works offline. |
| Return to **Traffic Analysis → Live inference** | Choose a validation sample or upload a compatible flow CSV. The loader checks input and prepares raw features. Processed validation rows already use the fitted representation. | For a short demonstration choose **Show one direct and one escalated flow**. It intentionally selects a pair by routing outcome. |
| Select **p10**, retain **Explanation first**, then click **Analyze flows** | The backend scores a batch, calibrates probabilities and applies the gate. A direct flow immediately produces a record. A routed flow receives SHAP, retrieval and Tier-2 processing. | Open the two cases side by side in sequence. The calibrated score is a model estimate. The route indicates whether additional analysis was requested. |
| Choose **Investigate selected flow** | The UI joins the analyst record with available routing details, attributions, retrieved passages and parsed output using the flow ID. | Trace a top feature to its contribution, inspect the retrieved passage, then the actual recommendation. Point to the review status if validation failed. Older recordings can lack entropy. |
| Open **Research Analytics**, then **Export** | Analytics reads completed experiment reports. Export applies the current filters and serializes the visible validated records. A replay package can also preserve available investigation evidence. | Compare the confusion matrix with the aggregate accuracy. Export CSV for tabular review or JSON for programmatic use. |

The analyst record carries the flow ID, final class, explanation, optional technique, numeric confidence, action, evidence list, tier reached and whether the LLM was invoked. For an escalated cache hit, `tier_reached` can be 2 while `llm_invoked` is false. [Record schema](../../src/schema.py) · [Dashboard entry point](../../app/demo.py)

**Demo recovery.** If local generation is unavailable, use the recorded walkthrough. On a second machine, import the genuine replay package in Traffic Analysis. The aggregate charts come from the published reports. [Examiner walkthrough and preflight](../17_review_guide.md)
