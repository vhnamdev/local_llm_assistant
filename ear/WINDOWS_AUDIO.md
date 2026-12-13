# Windows microphone/speaker → Pi Ear and Mouth

The Pi needs no microphone or speaker for this mode. Run the small client in
PowerShell **on Windows**. It records the laptop microphone, sends PCM16 mono
16kHz WAV over an authenticated SSH connection, displays Pi ASR/SLM/Rust results,
and plays the returned original emotion WAV on the laptop. NIMO does not speak;
there is no TTS output. Standard SSH by itself does not forward audio devices.

An experimental faster streaming backend can be selected explicitly after
updating both ends and staging its Pi dependencies/model; see
[ZIPFORMER.md](ZIPFORMER.md). General conversational superiority is unverified; it
does not change the existing motion guard or confirmation.

## Resident Ear/SLM with coordinated camera

Use the installed robot launcher from the updated Windows/desktop client:

```powershell
scp pi@raspberrypi.local:/home/pi/nimo/current/ear/laptop_audio.py .\laptop_audio.py
py .\laptop_audio.py --host pi@raspberrypi.local --robot
```

`--robot` selects `~/nimo/audio`: English Zipformer CPU1, frozen SLM already
loaded before ready, and a supervised headless CV process using the existing
MentorPi ROS camera. ASR and SLM stay resident until the SSH session closes.
Startup also warms native ASR with a discarded silent stream before ready.
While waiting for audio, SLM blocks without inference. Each voice request runs
Ear→conservative parser→SLM; `Heard:` displays final ASR text before planning.
CV640 continues;960 is deferred during a voice job and until one second idle,
then resumes. An already running960 pass can finish. Keep this terminal open
for repeated microphone requests; reconnecting reloads the models once.

The coordinator records CV classes/boxes and original receipt timestamps in a
new bounded JSON report under `/home/pi/nimo/runs/audio_cv_*.json` at shutdown.
It uses the headless measurement path, without a display/optical-flow viewer.
Do not start a second standalone Eye process alongside it. Closing the session
stops its own CV process and camera reader; existing vendor camera/motor
services are unchanged. No automatic startup on boot is installed.

To test an existing recording without capturing the microphone or playing sound:

```powershell
py .\laptop_audio.py --host pi@raspberrypi.local --robot --wav .\command.wav --save-response .\response01.wav
```

Input remains PCM16 mono16kHz, at most500KB. Use new output filenames. Optional
`--cv-source ros:/existing/socket` uses an explicitly started camera bridge;
`--cv-report /path/new.json` selects its report path. Plain client invocation
without `--robot` preserves the previous Whisper/explicit-backend route.

Early transcript events do not authorize motion. The client still waits for
the final guarded action and existing typed confirmation when drive mode is
explicitly enabled. No motor connection is opened by default. Old peers retain
the single-reply protocol; update both ends for early text.

[Integration evidence and limits](runs/runtime_integration_20261212/REPORT.md).
The live microphone test is deferred at the owner's request. Camera freshness
still needs acceptance work; inference rate does not establish a250ms deadline.

## Windows setup

Python3 and Windows OpenSSH (`ssh` and `scp`) must be available. Use the same
network/SSH target that reaches the Pi. In PowerShell:

```powershell
scp pi@192.168.0.73:/home/pi/nimo/current/ear/laptop_audio.py .
py -m pip install sounddevice numpy
py .\laptop_audio.py --host pi@192.168.0.73
```

SSH may ask to verify the host key and enter the Pi account password. The client
does not store it or bypass host verification. It keeps one SSH connection for
the terminal session, so it does not log in again for every utterance.

After `Pi ready`, press Enter, speak during the4s recording window, then wait for
the transcript, skill/arguments and nonverbal sound. `q` exits; Ctrl+C closes the
audio session. To choose a different recording duration use `--seconds 6`.
Python must be allowed to access the Windows default microphone; the default
Windows output device plays the sound. This is deliberate push-to-talk,
half-duplex, not continuous listening, a wake word or an audio emergency-stop.

The updated client prints the selected microphone name and starts recording
before showing `Speak now`. Wait for that message. To diagnose one utterance
without overwriting an earlier recording:

```powershell
scp pi@192.168.0.73:/home/pi/nimo/current/ear/laptop_audio.py .
py .\laptop_audio.py --seconds 6 --save-recording .\nimo_test.wav
```

This saves the local microphone input and exits after one response. Open the WAV
locally to check whether the beginning/end are present and the voice is clear.
Use a new filename for the next test. It does not automatically upload the saved
file elsewhere; only the normal SSH inference request is sent to Pi.

Initial command language is English, matching the frozen SLM. Try `Hello NIMO`
or `I am exhausted`. The Ear also accepts `--language vi`, but that does not
establish Vietnamese command understanding in the SLM.

To test the return-audio path without opening a microphone:

```powershell
py .\laptop_audio.py --host pi@192.168.0.73 --test-sound happy
```

To send an existing WAV or save the reply instead of playing it:

```powershell
py .\laptop_audio.py --host pi@192.168.0.73 --wav command.wav --save-response reply.wav
```

Input files must be PCM16 mono16kHz,.1–15s, at most500KB. Existing output files
are preserved. `--save-response` handles one request and then exits. The client
is a standalone file; Windows does not need Torch, YOLO, Rust or model weights.

## Execution scope

Pi service: `~/nimo/run -u -m ear.ssh_audio`, launched by SSH and closed at EOF.
It uses native whisper.cpp, the frozen hybrid SLM/Decision and the existing Rust
dispatcher. Language models load lazily and are reused within that SSH session.
First-request latency includes model startup. No TCP audio service or auto-start
daemon is installed. Temporary input WAVs are removed after recognition.

Rust `greet`/`express` return their selected greeting/emotion asset. Other outcomes
use explicit state cues: failure for unconnected/rejected skills, curious for
planned-only commands, warning for a stop request without a motor backend.
These are interface cues, never evidence that a movement/task completed.

This audio terminal has **no motor/sensor/task-execution backend**. Motion
requests display `planned_only`; a stop displays `stop_requested_no_motor_backend`.
It does not drive the robot, alter the existing250ms feedback limit, or resolve
the prior language/control integration issue. There is no newly available arm
or grounded perception skill merely because a transcript was recognized.

## Verification

Evidence: `ear/runs/ssh_audio_v1/`.

- PC and Pi:11 audio tests pass, covering the existing Ear/Mouth and new protocol
  trust boundaries, asset corruption, malformed requests and silence rejection.
- Real SSH client test: happy WAV returned and saved byte-for-byte equal to the
  original Pi asset; ALSA null-device decode succeeds on the PC.
- One real persistent SSH connection processes valid/invalid/valid requests,
  recovering from the error and returning the expected assets.
- Native Pi WAV→Ear→SLM→Rust→response-WAV roundtrip succeeds at transport level.
  The11s JFK sample is transcribed correctly, but the SLM again misroutes this
  unrelated speech to find_object(toy,orange); Rust marks it unconnected and the
  server returns failure. This is retained as a semantic failure, not a correct
  command or accuracy result. The cold functional test took10.23s server time
  (ASR5.38s) while another planner check was running; it is not a latency benchmark.
- Separate real frozen-planner/Rust checks: `Hello NIMO`→greeting,
  `I am exhausted`→gentle, `Go forward100cm`→planned-only/curious. These are
  text checks, not real microphone ASR accuracy tests.

**Owner Windows trial,2026-12-07:** the microphone→SSH→Pi path now produces
actual ASR results. A recognized `Hello everyone` routes to greeting. For the
reported utterance `can you go straight100 centimeters`, Ear instead transcribes
`any level of strength,100,same.`; SLM rejects it as unsupported and returns
failure. Input WAV was not retained, so microphone quality, truncation and
recognizer limitations cannot yet be separated. Audible Windows playback and
noisy-room accuracy remain unconfirmed.

An independent Pi text probe also finds that the *correct* sentence maps to
backward100cm in both raw SLM and hybrid modes; `Go forward100cm` maps forward.
This is a separate SLM generalization failure, not a repaired language model.
The updated client fixes an observable readiness bug: the old version printed
`Speak now` before opening the recording stream, which could invite speech too
early. That change does not establish better ASR accuracy. Two failing-before/
passing-after regressions verify readiness order and complete WAV capture;
PC/Pi13 audio tests pass. Evidence: `ear/runs/windows_capture_v2/`.
The new capture version still needs an owner Windows retest with a saved WAV.

Implementation references: microphone capture uses
[python-sounddevice](https://python-sounddevice.readthedocs.io/en/latest/installation.html);
Windows playback uses synchronous
[winsound WAV playback](https://docs.python.org/3/library/winsound.html).
