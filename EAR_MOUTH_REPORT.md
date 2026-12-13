# NIMO Ear + nonverbal Mouth — initial implementation

Historical implementation record. Current ASR work includes the
[native CPU/context correction and Medium quantization](ear/runs/whisper_native_20261212/REPORT.md)
and an [optional streaming INT8 speed backend](ear/ZIPFORMER.md).
Current evidence/acceptance status is in [PROJECT_STATUS.md](PROJECT_STATUS.md).
The [real-camera Ear+SLM+CV load report](ear/runs/triple_load_20261212/REPORT.md)
selects Ear→early transcript→SLM with continuous640 CV/deferred960. Text
p952.44s/full reply3.30s; CV3.90Hz. Same models, no production deployment.
Camera observation age p95~580ms still fails the250ms physical gate.

2026-12-07. Owner selected whisper.cpp for eventual Pi-local ASR and explicitly
rejected spoken/TTS output. With no supplied assets, owner authorized creating
or downloading robot-like emotion sounds. Implemented a native-engine Ear
adapter and an original nonverbal WAV pack/player, connected through Rust and
the existing optional-audio MuJoCo command console. No navigation training,
SLM/Decision weight/schema changes, Pi deployment or physical motor execution.

## Implemented

- Ear: pinned whisper.cpp CPU build and local multilingual tiny model;
  validated file input and explicit ALSA push-to-talk capture; bounded calls,
  cancellation, basic silence gate and temporary capture cleanup. Heavy ASR is
  native C/C++; capture/orchestration uses a thin Python adapter. No cloud ASR.
- Mouth:12 original PCM16 WAV chirps plus preview, deterministic generator and
  manifest. Whitelisted nonblocking ALSA playback, interruption, completion/error
  distinction and hung-player deadline. No Piper, TTS, text narration or speech.
- Rust: current greet/express action validation resolves the WAV name using
  shared Sound/Emotion helpers; explicit Gentle mapping. Legacy mock APIs remain.
- Runtime: optional Mouth on LanguageNavigation. Audio requests stop old motion,
  require valid schema/state and cannot masquerade as completed robot movement.
  Independent STOP latches motor stop before audio cleanup; slow speaker cleanup
  does not hold the motor-control lock.
- Console `--audio`: `/listen 4`, `/hear FILE.wav`, `/emotion happy`; all existing
  operator routes remain. Old motion is cancelled and speaker muted before Ear.
  ASR uses a worker; fresh observations are taken before language submission.
  ASR text is never routed through privileged `/route`/`/clear` parser commands.
  STOP cancels Ear; failed/cancelled recognition cannot restart a task. Actual
  waypoint completion/failure triggers happy/sad, with real playback status logged.

```text
Microphone / WAV → Ear (native whisper.cpp) → transcript
  → frozen Decision + generative SLM → validated Rust Skills/Tools
  → navigation / other connected execution
                              ↓ express or actual task event
                        emotion → existing WAV → local speaker
```

## Fresh evidence

Native engine commit `197887742188b0ca0368e350b6815e57a80e1375`, CPU-only x86_64
build. Tiny model SHA256:
`be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21`.
`ear/build_manifest.json` retains flags/architecture/binary identity. Setup was
rerun successfully from the pinned local source. Build again on Pi; an x86_64
executable is not deployable there.

The11s upstream JFK recording was correctly transcribed in roughly.39s on this
PC CPU. The downstream SLM misclassified the unrelated speech as finding an
orange toy, so the expected no_action check failed. The unconnected skill prevented
execution; that structural refusal is not counted as correct semantic rejection.
Both the initial failed assertion and final explicit negative result are retained.
This exposes an existing closed-domain language limitation; it is not repaired
or hidden in the Ear/Mouth change.

Four known-schema cases used the actual frozen SLM/Decision, real Rust executable,
original WAVs and ALSA playback: Hello there→greeting; Thank you→happy;
I'm exhausted→gentle; Guess what→curious. All four selected the expected files
and playback exited0. These are authored regressions, not independent speech or
emotion perception accuracy. File-based ASR and speaker playback were exercised;
no live microphone or Pi benchmark was performed.

The actual MuJoCo terminal smoke test exercised `/emotion curious`, a generated
gentle expression, file ASR→SLM→Rust, and STOP during ASR. Logs show playback
complete, the retained wrong-language-intent result, then recognition cancellation
and latched E-stop without motion. The test app was exited; it is not left running
as an always-listening service. Evidence:
`ear/runs/ear_mouth_v1/real_pipeline.json`, `initial_negative_failure.log`,
`console_smoke/events.jsonl`, `console_smoke/summary.json`.

Fresh automated checks:64 navigation +37 brain/audio tests =101 Python;
6 Rust Skills +2 Tools =8 Rust. All109 pass; Clippy all-targets with warnings
denied passes. New checks cover PCM assets/hashes/amplitude, strict WAV formats,
silence/missing-backend rejection, transcript JSON, native-process deadlines and
cancellation, player completion/failure/stop, Rust WAV routing and speaker shutdown
without blocking motor control. Process doubles are used only for faults; the
native ASR and ALSA evidence above uses real programs.

## Limits and next work

Initial listening is explicit push-to-talk, not VAD/wake-word/full-duplex/AEC.
The input speech model is separate from the approximately5M language/Decision
budget. Its ability to transcribe Vietnamese does not extend the English-trained
SLM's command semantics. Current SLM emits only happy/gentle/curious plus greet;
other pack emotions are operator/event choices. Robot affect is programmed output,
not evidence of emotional understanding.

Next measure microphone/noise/ASR errors, command correctness and end-to-end
latency, then build and benchmark on Pi with the combined workload. Physical
E-stop/watchdog stays independent of recognition; no acoustic stop guarantee or
real-world motor/arm safety claim follows from these tests. Navigation optimization
and arm work remain parked unless requested.

Run instructions: [Ear](ear/README.md), [Mouth](mouth/README.md),
[audio terminal](navigation/MUJOCO_CONSOLE.md). Dependencies/source:
[whisper.cpp](https://github.com/ggml-org/whisper.cpp). No third-party sound assets
were downloaded or redistributed.
