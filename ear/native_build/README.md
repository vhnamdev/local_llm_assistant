# Experimental bounded Moonshine native runtime

The published ARM Python wheel `moonshine-voice==0.1.6` created 22 process
threads in our model-load probe. Restricting CPU affinity made inference slower.
The matching released source already implements `MOONSHINE_ORT_SINGLE_THREAD`;
the published wheel tested here did not expose that knob. Build the unchanged
source at commit `d8d8fa29d05ca67441a7719e70099f9f48917a93` to test it.

This is an isolated candidate build. It does not modify NIMO's current venv,
vendor ROS, sensor services, motor service, or installed whisper.cpp.

Source retrieval on the PC (select ARM dependencies rather than all platforms):

```bash
git clone --filter=blob:none --sparse --depth 1 --branch v0.1.6 https://github.com/moonshine-ai/moonshine.git /tmp/nimo_moonshine_source
cd /tmp/nimo_moonshine_source
git sparse-checkout init --cone
git sparse-checkout set core/ort-utils core/bin-tokenizer core/moonshine-utils core/cpp-annote core/moonshine-tts core/third-party/Eigen core/third-party/kaldi-native-fbank core/third-party/kissfft core/third-party/utf-8 core/third-party/doctest core/third-party/utf8proc core/third-party/nlohmann core/third-party/onnxruntime/include core/third-party/onnxruntime/lib/linux/aarch64
git rev-parse HEAD
```

Verify the commit above, then copy `core/` to a fresh temporary directory on Pi.
The actual configure/build commands were:

```bash
cmake -S /tmp/nimo_shared_20261211/native_source/core -B /tmp/nimo_shared_20261211/native_build -DCMAKE_BUILD_TYPE=Release -DMOONSHINE_TTS_BUILD_ONNX=ON -DCMAKE_CXX_FLAGS=
cmake --build /tmp/nimo_shared_20261211/native_build --target moonshine -j2
```

The attempted `MOONSHINE_TTS_BUILD_ONNX=OFF` build is rejected: it first required
an additional include path, then its shared library retained unresolved TTS ABI
symbols. Build the complete library ABI instead. NIMO still only calls ASR;
no speech synthesis or TTS voice/model downloads are added.

Stage a **separate** copy of the pinned Python package in a fresh directory,
replace its `moonshine_voice/libmoonshine.so` with the new binary and place the
matching vendored `libonnxruntime.so.1` next to it. Do not replace the original
wheel until loader, transcript parity, resource and concurrency checks pass.

Run the candidate in a fresh process, setting these before model loading:

```bash
MOONSHINE_ORT_SINGLE_THREAD=1 PYTHONPATH=/path/to/candidate-package:/path/to/nimo /path/to/python -m ear.moonshine --model-path /path/to/medium-model --model-arch medium --wav speech.wav
```

An SDK lacking the flag silently ignores the environment setting. Validate the
actual loaded binary, its C API version (30000), model output and process thread
count; the environment value alone is not evidence of bounded execution.
Record binary/model hashes, compiler/CMake flags and same-input benchmarks.
`MOONSHINE_ORT_SINGLE_THREAD=0` on the same rebuilt binary supplies the default
thread-pool comparator when isolating threading from the Release build.

The initial single-thread build used unchanged source. The follow-up
`thread_budget.patch` adds `MOONSHINE_ORT_NUM_THREADS=1..8` and disables idle
spinning for that explicit budget. Apply it with `git apply` before the build
commands above. It is a small experimental patch on the pinned source, not a
published upstream release. Validate it with `validate_runtime.py`; malformed
values must reject model initialization. Use `MOONSHINE_ORT_NUM_THREADS=2` with
the patched package for the two-thread trial. Upstream MIT/third-party licenses apply. Preserve the
upstream `LICENSE` alongside a staged runtime. Core/TTS/diarization upstream
suites requiring additional assets are separate from the NIMO ASR integration
checks; do not label the complete SDK validated from a few ASR fixtures.

## Final trial artifacts

`artifacts_aarch64/` contains the selected patched `libmoonshine.so`, matching
`libonnxruntime.so.1`, source/patch/binary hashes in `build.json`, upstream
licenses, and `native_validation_final.json`. The seven native cases pass:
1/2/8 load API 30000 with 1/6/36 process threads respectively; 0/9/x/empty
reject initialization. The SDK reports a generic error with code 0 on invalid
configurations, so the validation checks actual load rejection, not that code.
The setting is a per-session budget, not total process thread count.

Use the patched package with `MOONSHINE_ORT_NUM_THREADS=2` (the explicit budget
takes precedence over the legacy single-thread flag). For example:

```bash
python ear/native_build/validate_runtime.py --package /path/to/patched-package --model /path/to/medium-model --report /path/to/fresh-validation.json
```

Final standalone 24-clip WER remains 1.779%; p95 9.87s, RTF 0.700. Shared
continuous 640 vision still leaves long-file ASR RTF 1.046. See
[complete evidence](../GENERAL_ASR_REPORT.md); this build is not production
acceptance and the full upstream native suites were not run.
