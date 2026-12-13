# NIMO Mouth — nonverbal WAV only

Owner decision: NIMO does not speak. Mouth has no text-to-speech engine, spoken
templates or generated dialogue. It selects a short prerecorded WAV expressing
an emotion or robot state, then plays it through the local ALSA output.

The initial pack contains12 original procedural chirps: `greeting`, `happy`,
`gentle`, `curious`, `sad`, `angry`, `sleepy`, `surprised`, `success`, `failure`,
`warning`, `thinking`. These use synthesized tones/envelopes, not sampled speech
or copied Microduck recordings. Robot-chirp inspiration is stylistic; no claim
of matching a specific robot's sound bank or perceptual emotion accuracy.

All files are PCM16 mono24kHz, below.25 full-scale peak, under one second each.
`sounds/preview.wav` plays the pack in order with gaps; `sounds/manifest.json`
records source, hashes, durations and preview timing. User playback volume
remains a system setting. Runtime reads these files; generating a replacement
pack is a separate explicit operation.

```bash
python -m mouth.player happy
python -m mouth.player curious
aplay -q mouth/sounds/preview.wav
python -m mouth.generate_sounds
```

`WavMouth.play` validates the selected WAV and starts `aplay` asynchronously.
There is a strict name whitelist, no shell or caller-supplied text synthesis.
Missing/malformed assets/player failures are reported. Starting output is
`audio_started`, not proof of completion; `poll` distinguishes playing, complete
and failed. New output interrupts the previous sound. STOP terminates playback;
`poll` enforces a process deadline for a hung player; callers must poll while
playback is active, as the CLI and robot console do.

## Rust and SLM mapping

The existing Rust `greet`/`express` dispatch now returns a sound request:
`{"kind":"sound","file":"gentle.wav"}`. Rust shares the existing Sound and
Emotion mappings; `Gentle` was added explicitly rather than silently mapping it
to sadness. The old mock helpers remain for their existing callers; live output
uses the sound request plus `WavMouth` and does not report mock playback as real.

The evaluated SLM vocabulary currently exposes happy/gentle/curious and greet.
The remaining pack entries are available to operator/event logic, not newly
trained SLM emotions. In the audio-enabled MuJoCo console, `/emotion happy`
previews a sound directly. A completed operator waypoint triggers happy; a failed
waypoint triggers sad. Those events come from actual task state. Other events
are not automatically announced, and no spoken output is generated.

Output is opt-in with the console's `--audio` flag; existing silent navigation
commands remain compatible. Ear stops Mouth before recording. Full duplex,
acoustic echo cancellation and a learned emotional state are not implemented.

Listen to [all sounds](sounds/preview.wav), [happy](sounds/happy.wav),
[gentle](sounds/gentle.wav) or [curious](sounds/curious.wav).
