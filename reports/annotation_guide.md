# Independent sentiment annotation protocol

Status: prepared, not executed. Do not substitute model or agent labels for human work.

The target is the sentiment expressed in the text toward the App/service or
shopping experience. Rate the expressed meaning, not a hypothetical star score.
Annotators must not see the source star rating, quality flags, model prediction,
or proxy labels. Read only the blinded sample's original text and App name.

- **negative**: clear dissatisfaction, complaints or a harmful experience.
- **positive**: clear satisfaction, praise or a beneficial experience.
- **neutral**: intelligible factual text or a question with no clear positive or negative evaluation.
- **uncertain**: insufficient meaning, unsupported language, ambiguous sarcasm, or mixed sentiment without a clear dominant direction.

Do not infer sentiment merely from a word such as “refund.” Consider context.
A factual refund question may be neutral; refusal to refund with expressed
frustration is negative. Use uncertain for unintelligible emoji-only or truncated
comments; do not automatically count them as neutral. Do not remove these rows.

Preserve keys exactly. Complete every label. Record annotator identifier, date,
language competence and guide version (1.0). Keep labels separate from model
artifacts. A second annotator should independently label the same blind sample;
report agreement and disagreements before adjudicating. Do not claim inter-rater
reliability from a single annotator. Archive the initial labels separately.

After labels are locked, evaluate once. Inspect errors by label, App, text length,
language uncertainty and mixed sentiment. Report sample counts and uncertainty
coverage; with a small convenience holdout, avoid population-level conclusions.
Do not use the reserved human sample to select thresholds or tune the model.
