# NIMO Ear — whisper.cpp, local CPU

For a Pi without audio hardware, the Windows laptop can provide the microphone
and speaker through a persistent SSH audio client. See `WINDOWS_AUDIO.md` for
PowerShell setup, push-to-talk, returned emotion WAVs and tested limitations.

Ear converts explicit microphone/WAV input into text. Acoustic inference runs in
native C/C++ `whisper-cli`; the small Python adapter manages capture, files,
cancellation and the existing Python brain/control interface. No cloud ASR or
Python Whisper/Torch speech model is used. The SLM/Decision models are unchanged.

From the repository root:

```bash
python -m ear.setup_whisper_cpp
python -m ear.whisper_cpp --wav ear/vendor/whisper.cpp/samples/jfk.wav
python -m ear.whisper_cpp --listen 4
```

Setup needs Git, CMake, a C++ toolchain and network access for the initial source
and model downloads. Runtime uses local files. It pins whisper.cpp commit
`197887742188b0ca0368e350b6815e57a80e1375`, verifies the multilingual tiny model
checksum and records CPU flags, architecture, source/model/binary hashes in
`build_manifest.json`. Vendor/build and model directories are ignored by Git.
Existing checkouts with another commit are rejected rather than overwritten.

Setup enables `GGML_NATIVE=ON` to use the target CPU's instructions. Earlier
setup used OFF: the Pi5 build missed dot-product and FP16 vector acceleration.
Rebuild on the actual target; a Pi5-specific binary is not a portable Pi4 binary.
The isolated rebuild and quantization measurements are recorded in
`runs/whisper_native_20261212/`. Production binaries were not replaced.

On Raspberry Pi, run setup there to build for ARM. An ARM64 build is now
deployed at `/home/pi/nimo/current`; its build manifest records `aarch64`.
Keep its shared libraries with the build tree; do not copy the PC x86 executable
as a Pi binary. Model weights are architecture independent. Pi file inference
and SSH WAV roundtrips have been verified, not physical Pi microphone input.
The current initial model is tiny; choose/benchmark larger or quantized
models later instead of treating this smoke test as sufficient speech accuracy.

For the optional native INT8 streaming backend, measured speed/accuracy tradeoff
and pinned dependencies, see [ZIPFORMER.md](ZIPFORMER.md). It is explicitly
selected through the SSH/laptop `--asr-backend zipformer` flag and has not
established general conversational superiority over Whisper Small; the fresh
clean-reading comparison is recorded in its report.

Input is PCM16 mono16kHz, .1–15s. Microphone input uses explicit `arecord` capture
for1–10s, default ALSA device; temporary recordings are removed after ASR. Check
the target device configuration before microphone use. File input rejects invalid,
truncated or nearly silent audio. This basic energy gate is not a trained VAD,
noise suppressor, wake word or echo canceller. Backend calls have deadlines and
can be terminated with `cancel`; no invented transcript is returned on failure.

The tested short encoder context is retained for compact Tiny/Base/Small GGML
architectures. Medium/Large or unknown model metadata use full1500 context:
trimming made Medium repeat sentences. This fixes the observed repetitions at
a substantial latency cost; larger quantized weights do not guarantee realtime.

English is the initial command language, matching the evaluated SLM schema.
The multilingual ASR also accepts `--language vi`, but Vietnamese recognition
does not establish Vietnamese command understanding in the current SLM.

## Robot console

```bash
PYTHONPATH=brain python -m navigation.mujoco_console --audio \
  --report-dir navigation/runs/my_audio_session
```

Enter `/listen 4` for four seconds of microphone input, or
`/hear /absolute/path/command.wav` for a file. Ear cancels old motion and mutes
Mouth before capture. ASR runs separately from the physics loop; its result uses
fresh state before SLM/Rust execution. Recognized text goes to the language API,
never the privileged slash-command parser. `Stop!` cancels capture/ASR and latches
E-stop; an old result cannot restart motion. This first version is push-to-talk,
not always listening or hands-free acoustic emergency-stop certification.

The native engine correctly transcribed the upstream11s JFK sample in about.39s
on this PC CPU. That sample is not a robot command. The downstream SLM wrongly
classified it as `find_object(toy,orange)`; it was not executed because the skill
is unconnected. This negative result is retained, not counted as correct rejection.
Pi file inference is now verified; independent ASR accuracy and real microphone
results remain unestablished. See `WINDOWS_AUDIO.md` for the latest transport test.

See [Ear/Mouth report](../EAR_MOUTH_REPORT.md) and
[upstream whisper.cpp CLI](https://github.com/ggml-org/whisper.cpp/tree/master/examples/cli).

Robot command compression before the frozen SLM: [behavior, coverage, Pi timings and limits](COMMAND_INPUT.md). Original speech remains available; ambiguous metric motion and inconsistent model output are refused.
