# 1. Why build Cascade-XID?

Imagine sitting at an analyst's desk with a table of connections from a network. Each row is a **flow**. It summarizes activity over an interval, including how long the connection lasted and how packets and bytes were distributed. For the historical CICIDS2017 data we also know a label. For a newly uploaded flow, that label is the answer the analyst wants to infer.

**Problem statement.** Given a flow's measured features, predict its traffic class quickly. When the prediction is uncertain, decide whether spending additional computation on an explanation and a second opinion helps. The project studies both decisions because a good choice of cases for review can still lead to poor final verdicts.

## Why accuracy alone would miss the problem

Of the 504,463 known-class test flows, 419,297 were Normal. A rule that always said Normal would score about 83.12% accuracy and miss every attack. A useful evaluation has to ask whether each attack family is detected, how many alerts are false positives, and where the errors go after escalation. [Split counts and per-class results](../../reports/submission.md)

A classifier can quickly rank seven classes, but a probability alone gives an analyst little indication of which measurements drove the decision. A local language model can express evidence in sentences, but it consumes tokens and time and can produce unsupported claims. The research question is whether the classifier's uncertainty can direct this extra work to the flows most likely to need it.

## A 30-second opening for the presentation

> We study intrusion detection from network-flow measurements. A fast classifier scores every flow. A calibrated gate selects uncertain cases, where a local language model receives feature attributions and security references. We tested whether the gate finds the classifier's mistakes and whether the second opinion improves detection. The gate concentrated errors very effectively. In our original experiment, letting the language model overwrite the verdict reduced detection quality.

**Check your understanding.** Could a flow be confidently classified as an attack and bypass Tier 2? Yes. The gate decides whether Tier 1 needs help. The predicted traffic class and the decision to escalate answer different questions. [Measured routing comparison](../../reports/e3_error_capture.json)
