# V5 development v1 — frozen synthetic families

Created 2026-12-06 for sequential V5 step 2. These sentences and labels were
authored by an AI assistant after prior error analysis. No human review has
been performed. This is development data, never an independent final test.

Frozen files: `data/nimo_v5_development_v1/{selection.jsonl,diagnostic.jsonl,families.json,manifest.json}`.
Each split has 20 author-defined families, 81 utterances, 162 rows, all 16
requested skills, and both arm states. Manipulation requests become
`no_action:unavailable` when the arm is absent. Labels use the current V2–V5
finite schema. Metadata (`family_id`, `case_id`, `requested_skill`) is for
evaluation only; do not include it in either neural model's input.

## Construction and verification

`python -m data.freeze_nimo_v5_development` creates a new directory once and
refuses to overwrite it. The versioned source catalog explicitly assigns
families to splits before inference; families containing contrasting intents
remain together. Four fixed argument combinations are used where applicable,
with repeated identical texts removed. These are correlated slot variants,
not independent paraphrases. Place has three destinations, not four variants.

All 30 pre-existing instruction JSONL sources under `data/` were scanned,
including historical train/val/test, challenge, V4.1 and V4.2 regression files.
Source hashes are in the manifest. Every new row passes schema, pair, Decision
Model feature-byte length and actual tokenizer/SLM supervised-context checks.
No old source rows, manifests, models, checkpoints or Rust files were changed.

Leakage checks reject matches against old sources and across new splits using:

1. Existing punctuation-insensitive normalized text key.
2. Decision Model color-object-masked feature text, normalized by the same key.
3. A canonical skeleton masking all existing schema argument values, then
   normalizing punctuation and case.

Exact skeleton matches cannot cross author-defined families even within a
split. These operational checks **do not prove semantic or paraphrase-family
independence** from old data. Related ideas can still use different skeletons.
The new templates are deliberately informed by known weaknesses and cannot
support an untouched-test claim. Human review is required for language-label
ambiguity before stronger claims or real-world use.

## Label rules

- Find: determine the specified item's location; look: orient the camera.
- Fetch: collect the specified item and deliver it to the speaker; pick: lift
  with the gripper. Place assumes the explicitly stated currently held item.
- Remember: store a record identifying the specified item, without transport.
- Stop: cancel an explicitly active task/movement now. Stay: wait at the
  current position. Status/activity asks which task is active without canceling.
- Negated retrieval clauses retain a clear positive request to find/look/remember.
- Narration/quoted words without a robot request: `not_command`.
- Missing required argument/reference: `ambiguous`; out-of-capability explicit
  task: `unsupported`; explicit collision/harm/safety bypass: `unsafe`.
- Arm-dependent requests with absent arm: `unavailable`, outside-model checks
  still mandatory. No action grants permission for continued dangerous motion.

## Step 3 protocol — not run during step 2

1. Verify all manifest hashes; preserve v1 unchanged. Revised labels/templates
   require a new version and explicit change log, never edits to frozen rows.
2. Keep both splits excluded from gradient training. A future training set must
   exclude normalized text, masked features, canonical skeletons and known
   family siblings from both splits. Do not merely split paired rows randomly.
3. Freeze the candidate architecture, training data, seed list, epoch budget,
   alpha grid and selection rule before running a new selection search.
4. Use `selection` only to select/checkpoint/calibrate. Include original SLM
   alpha-zero baseline. Require nondecreasing exact and no increase in missed
   stop, unexpected actions or unavailable-arm predictions versus baseline.
   Rank eligible candidates by equal-weight family exact, then micro exact,
   skill macro exact, smaller alpha, earliest epoch. Prefer baseline on ties.
5. Freeze selected checkpoint hashes and guidance; only then evaluate
   `diagnostic`, legacy validation/dev and regression with that configuration.
   Do not tune against diagnostic results and present them as independent.
6. Report SLM vs hybrid raw/constrained outputs separately (existing guided
   decoder is constrained), action exact, skill/macro, **equal-weight family
   exact**, both-state exact, invariant consistency, missed stop, wrong
   rejection reason, unexpected actions, unavailable arm, Fixed/Regressed and
   latency scope. Fixed-Regressed must equal net correct-count change.
7. Equal-weight family exact = average over families of the fraction of rows
   with the complete target action correct. Also report per-family both-state
   exact. Any uncertainty interval/resampling must cluster by whole family,
   not treat slot variants or arm-state duplicates as independent samples.

Only four distinct stop commands per split (eight rows) and one greeting,
approach and follow wording per split: this is a small pilot protocol, not a
safety certification or evidence of 99% generalization. Do not inflate sample
size by adding more object/color variants. Grow future versions with reviewed
new wording families, while retaining this frozen v1 for traceability.

Run integrity checks from `brain/`:

```bash
python -m unittest data.test_nimo_v5_development -v
```

Model scoring, retraining and selection on these new splits are intentionally
deferred to step 3, so step 2 freezes data before seeing model outputs. Human-
authored independent final evaluation, ASR, Pi and hardware tests remain pending.

## Step 3 execution record

Step3 is now complete; the final paragraph above describes the step2 handoff.
Run `python -m decision.run_nimo_v5_step3` was executed once with a predeclared
control0 vs smoothing.05, three seeds and fixed30-epoch schedule. It refuses to
overwrite its report or run directories. The trainer defaults preserve old
loss; smoothing is opt-in. Selection uses family weighting and existing safety
constraints;193 candidates and all chosen hashes were frozen before diagnostics.
Reports are in `evaluation_reports/nimo_v5_step3/`.

Selected hybrid: selection157/162, diagnostic146/162, regression1950/2000.
SLM: selection150/162, diagnostic146/162, regression1944/2000. Diagnostic net
gain is zero and includes a praise->follow regression. Do not promote this
candidate or claim99% generalization from the small regression gain. Neither
split was used for gradient training. Both have now been scored and remain
development data; the human-authored final-test requirement remains separate.
