# Ear → short robot command → frozen SLM

**Follow-up fix:** an SLM move/turn is now refused unless a complete parsed
intent exists and matches all arguments. The owner-file quantity/negation
failures below were reproduced and fixed;45 relevant tests plus actual Pi
replay and six short voice requests verify the checked cases. ASR recognition
accuracy and arbitrary utterance grouping are separate, still limited. See
[fix and three-model evaluation](runs/fix_motion_20261211/FIX_REPORT.md).

Owner chose robot-command compression rather than general conversation
summarization. `AudioSession.plan` now calls
`brain/inference/command_input.py` before the existing frozen Decision+SLM.
There is no additional language model, model download or learned parameter.
The public `LanguagePlanner.predict` and frozen evaluation baseline are unchanged.
The new behavior applies to the Ear SSH/Windows command route in this workspace;
production Pi files have not been replaced.

Example:

```
Hello Nimo, could you please move forward one hundred centimeters for me?
→ move forward 100 centimeters
→ frozen SLM → action consistency check → Rust → existing motion confirmation
```

The original transcript is preserved in the `asr` response and in
`language_input.original`. `language_input.text` is the short input; status and
rejection explain compaction or refusal. This is diagnostic metadata, not an
additional prompt sent to the model.

## Small, deliberate coverage

- Strip only anchored greeting/politeness wrappers, normalize whitespace/case,
  and remove final sentence punctuation. Do not extract an arbitrary imperative
  from surrounding prose or discard meaningful clauses.
- Full-match single metric move/turn forms, including direction before/after
  quantity, a small explicit number-word vocabulary, cm/meters and degrees.
  Exact Decimal conversion, no rounding or silent clipping. Only the existing
  schema values are accepted: distances 10/20/30/50/100cm; angles
  15/30/45/90/180 degrees. Signed/unknown/incomplete numbers are not guessed.
- Recognized camera-turn phrases retain their object/color semantics and are
  checked against `look`, not interpreted as chassis rotation.
- Unsupported/unparsed motion, negated/conditional/quoted movement, corrections
  and multi-action movement return `no_action`; they are not simplified into
  unconditional motion. Repeated words are not automatically deleted.
- Other skill texts receive wrapper/whitespace normalization only; this is not
  a semantic parser for every robot skill or arbitrary paragraphs. Unknown
  input remains subject to the existing Decision byte/context limits.

For every model-generated metric move/turn, require a complete parsed intent.
Compare the SLM's full action and arguments against
the preserved intent. Any wrong skill, direction, distance or angle becomes
`no_action:ambiguous` with `prediction_mismatch`; no pending movement is created.
Do not silently repair and execute a wrong SLM output. The existing Rust
validation, arm capability rules and confirmation remain. S/Esc/Ctrl+C handling
and sensor freshness are unchanged. This does not repair the frozen model itself.

A sentence such as “if the way is clear, move forward…” is intentionally refused
rather than dropping its condition. “Move forward … then turn…” is refused
rather than executing only half. General conversational summarization and
multi-step task planning need separate designs and evaluation.

## Actual Pi text-only measurement

Pi identifies as Raspberry Pi 5 Model B Rev 1.1. Existing vendor ROS/RF2O remain
on. Warm model, configured Torch intra-op budget 1, seven repetitions alternating
baseline/short route for each sentence. Native libraries may create additional
OS threads; this is not a claim of one total process thread. Baseline is original
Decision+SLM; short route includes compaction, consistency checking, Rust dispatch
and sound-reply construction. Neither route sends motor commands.

| Request | Prompt tokens before → after | Original model p50 / p95 ms | Full short route p50 / p95 ms |
| --- | ---: | ---: | ---: |
| Polite forward 100cm | 110 → 65 | 2010 / 2598 | 381 / 586 |
| Polite right 90deg | 123 → 58 | 2130 / 2800 | 342 / 437 |
| Backwards half a meter | 90 → 65 | 1161 / 1791 | 357 / 762 |
| Find red cup | 90 → 53 | 1567 / 2071 | 379 / 898 |

For these four examples, warm median improvement is ~3.25–6.23x. Cold model
initialization, ASR, microphone, vision, rendering and network are excluded.
The first two and object request preserve the baseline's expected action; the
half-meter baseline returned `no_action:unsafe` while the shortened model returns
the requested backward50cm. This is observed behavior on hand-selected examples,
not an independent accuracy estimate. No claim of a sensor-deadline-safe motor
pipeline follows from these timings; no freshness limits were increased.

Three negated/conditional/multiple-motion examples return no_action in ~1.6–2.5ms
without loading the SLM (imports/cache already warm in this process).
Raw results, source hashes and the exact profiler are in
`runs/improve_20261211/{compression_pi.json,nimo_compression_profile.py}`.
A temporary package namespace stages the new helper/server alongside production
read-only model assets; no installed Pi package was edited.

## Verification and remaining work

43 tests pass across command compression/integration, existing navigation,
Ear/ASR, streaming, transport and confirmation. Tests cover physical unit
preservation, unsupported magnitudes without rounding, negation, quotation,
conditionals, multi-action rejection, actual original/short model inputs,
wrong SLM direction/magnitude rejection, and no motor call before confirmation.

The earlier ASR improvement experiment changed update cadence 2→4 seconds:
same development WER/CER, RTF 0.700→0.590, p95 9.87→8.36s. It did not improve
recognition accuracy. Source is preserved as a separate experiment; the main
Moonshine adapter remains at 2 seconds because fresh/shared validation was
paused when the owner switched focus. `holdout24_v2.json` is incomplete and
must not be scored or cited as a final comparison. The first fresh attempt had
a manifest-field mismatch before scored rows; its failure log is preserved.

Next: unseen owner utterances and adversarial semantic regression data, actual
ASR→compression→SLM timing, then shared camera/Ear load and deployment review.
The owner's phone recording can supply later audio; collection is postponed.
No compression behavior is yet validated on arbitrary long spontaneous speech.
