# V5 step 4 — independent human and real ASR evaluation

Preparation complete; actual evaluation is awaiting external data. There are
no human-authored independent-test or real-ASR results in the repository.
Do not mark this step complete or replace the missing data with AI sentences.

Frozen comparison: `evaluation_reports/nimo_v5_step4/plan.json` identifies the
V4.3 JS00 SLM and step3 smoothing seed42 epoch10 Decision checkpoint by SHA256,
category guidance alpha1 and floor mix.02. No new seed, epoch, mode or alpha
selection is allowed using final-test results. SLM remains the primary baseline;
the hybrid is an experimental comparison, not a promoted runtime.

## Data to obtain

A person writes new English robot commands without copying old templates,
viewing model predictions or adapting known failed examples. Give the author
the action schema and capability rules from GOAL.md. Have a person review the
intended full action labels before scoring. Record authorship/reviewer and
date; provenance is reported, not automatically proven by software.

Cover all16 skills, all rejection reasons, stop/stay/status contrasts, negation,
ambiguous inputs, out-of-domain and explicit unsafe requests. Keep related
wording families grouped. Approximately100 distinct typed utterances across
at least20 families is a useful initial collection target, with a substantial
stop/rejection portion; it is not a statistical guarantee or an acceptance
shortcut. Smaller submissions can be evaluated as pilots with explicit counts.

For the separate ASR arm, obtain actual human audio and the real ASR output,
not AI-invented misspellings. Preserve reference transcript, intended label,
recognized transcript, audio SHA256, ASR engine/model/version/settings and
recording conditions. A typed transcript with no audio/ASR provenance cannot
support a measured speech-pipeline result. Keep the intended utterance and its
ASR versions in one family; do not count them as independent language evidence.

## File contract

Prefer JSONL using the existing `{text,state,target}` schema plus `family_id`.
Each command has one row per boolean `arm_available` state. `target` contains
the exact existing skill and arguments. Unavailable manipulation becomes
`no_action`/`unavailable`; invariant actions retain the same target. In the ASR
arm, `text` is the actual recognized transcript and the label is the reviewed
intended action. Keep reference text and recording provenance alongside it.

The submitter can also provide a different existing human-data format; inspect
and convert it without changing text/meaning or inventing human labels.
Do not manufacture placeholder utterances to fill coverage gaps. Missing
coverage is reported. Neither model may receive labels or family metadata.

## Evaluation once data arrives

1. Inspect authorship, annotations and audio/ASR provenance. Resolve labeling
   ambiguity with the human reviewer before displaying model predictions.
2. Validate schema, paired states, lengths and overlap with all historical
   data and both synthetic development splits. Exact masked-skeleton exclusion
   does not prove semantic independence; record human review and limitations.
3. Freeze raw data, reviewed labels, family groups and provenance hashes before
   inference, together with the existing model plan hash. Preserve raw inputs.
4. Reuse `load_slm`, `load_decision`, `predict`, `guided_predict` and
   `development_metrics` from the existing decision/evaluation modules. Produce
   separate SLM raw/constrained and fixed hybrid constrained predictions, with
   typed/ASR results separated. Do not train or calibrate here.
5. Report exact/skill/macro/family/paired metrics, all safety errors,
   Fixed-Regressed accounting, latency scope and complete predictions. Cluster
   uncertainty by family. No automatic hardware execution is involved.
6. Update PROJECT_STATUS.md, GOAL.md and V5_FOUR_STEP_REPORT.md with actual
   counts, hashes and failures; only then mark independent evaluation complete.

Human review of already scored synthetic v1 is useful label auditing, but
does not make that set an untouched independent human-authored final test.
Pi latency, controller safety and physical task success remain separate tests.
