from math import gcd
from pathlib import Path
import wave

import numpy as np

from scipy import signal, fft

from .config import load_config


def load_audio(path, target_sample_rate=16000):

    waveform = None
    if Path(path).suffix.lower() == '.wav':
        with wave.open(str(path), 'rb') as wav:
            if wav.getsampwidth() == 2 and wav.getcomptype() == 'NONE':
                sample_rate = wav.getframerate()
                data = wav.readframes(wav.getnframes())
                if len(data) != wav.getnframes() * wav.getnchannels() * 2:
                    raise ValueError('Truncated input WAV')
                waveform = np.frombuffer(data, '<i2').reshape(-1, wav.getnchannels()).astype(np.float32).mean(axis=1) / 32768
    if waveform is None:
        import soundfile as sf
        waveform, sample_rate = sf.read(str(path), dtype='float32', always_2d=True)
        waveform = waveform.mean(axis=1)

    if waveform.size == 0:
        raise ValueError(f"Empty audio: {path}")

    if sample_rate != target_sample_rate:

        common = gcd(
            sample_rate,
            target_sample_rate
        )

        waveform = signal.resample_poly(
            waveform,
            up=target_sample_rate // common,
            down=sample_rate // common
        )

    waveform = np.asarray(
        waveform,
        dtype=np.float32
    )

    if not np.isfinite(waveform).all():
        raise ValueError(f"Invalid waveform: {path}")

    return waveform, target_sample_rate


def save_audio(path, waveform, sample_rate=16000):

    import soundfile as sf
    sf.write(
        str(path),
        waveform,
        sample_rate,
        subtype="PCM_16"
    )


def audio_rms(waveform):

    if waveform.size == 0:
        return 0.0

    return float(
        np.sqrt(
            np.mean(waveform ** 2)
            + 1e-12
        )
    )


def augment_waveform(waveform):

    waveform = waveform.copy()

    # Random volume augmentation
    if np.random.random() < 0.5:

        gain = np.random.uniform(
            0.5,
            1.5
        )

        waveform *= gain

    # Add white noise with random SNR
    if np.random.random() < 0.3:

        snr_db = np.random.uniform(
            10,
            30
        )

        signal_power = np.mean(
            waveform ** 2
        )

        noise_power = (
            signal_power
            / (10 ** (snr_db / 10))
        )

        noise = np.random.normal(
            loc=0,
            scale=np.sqrt(noise_power),
            size=waveform.shape
        ).astype(np.float32)

        waveform += noise

    return np.clip(
        waveform,
        -1.0,
        1.0
    ).astype(np.float32)


class LogMelFrontend:

    def __init__(self, config=None):

        config = config or load_config()

        audio_config = config["audio"]

        self.sample_rate = audio_config["sample_rate"]
        self.n_fft = audio_config["n_fft"]
        self.win_length = audio_config["win_length"]
        self.hop_length = audio_config["hop_length"]
        self.n_mels = audio_config["n_mels"]
        self.f_min = audio_config["f_min"]
        self.f_max = audio_config["f_max"]
        self.epsilon = audio_config["log_epsilon"]

        if self.win_length != self.n_fft:
            raise ValueError(
                "V1 requires win_length == n_fft"
            )

        # Periodic Hann window
        self.window = signal.get_window(
            "hann",
            self.win_length,
            fftbins=True
        ).astype(np.float32)

        # [80, 201]
        # HTK mel frequencies with Slaney area normalization; no librosa/numba runtime.
        mel = np.linspace(2595 * np.log10(1 + self.f_min / 700),
                          2595 * np.log10(1 + self.f_max / 700), self.n_mels + 2)
        hz = 700 * (10 ** (mel / 2595) - 1)
        frequencies = np.fft.rfftfreq(self.n_fft, 1 / self.sample_rate)
        ramps = hz[:, None] - frequencies[None, :]
        differences = np.diff(hz)
        self.mel_filter = np.maximum(0, np.minimum(-ramps[:-2] / differences[:-1, None],
                                                  ramps[2:] / differences[1:, None])).astype(np.float32)
        self.mel_filter *= (2 / (hz[2:] - hz[:-2]))[:, None]

    def frame_count(self, num_samples):

        if num_samples <= 0:
            return 0

        if num_samples < self.n_fft:
            return 1

        return (
            (num_samples - self.n_fft)
            // self.hop_length
            + 1
        )

    def _extract_frames(self, waveform):

        if waveform.size < self.n_fft:

            return np.empty(
                (0, self.n_mels),
                dtype=np.float32
            )

        frames = np.lib.stride_tricks.sliding_window_view(
            waveform,
            self.n_fft
        )[::self.hop_length]

        # [time, 400]
        windowed = frames * self.window

        # [time, 201]
        spectrum = fft.rfft(
            windowed,
            n=self.n_fft,
            axis=-1
        )

        power = np.abs(spectrum) ** 2

        # [time, 201] @ [201, 80]
        # -> [time, 80]
        mel = power @ self.mel_filter.T

        log_mel = np.log(
            np.maximum(
                mel,
                self.epsilon
            )
        )

        return np.ascontiguousarray(
            log_mel,
            dtype=np.float32
        )

    def extract(self, waveform):

        waveform = np.asarray(
            waveform,
            dtype=np.float32
        ).reshape(-1)

        if waveform.size == 0:
            raise ValueError("Empty waveform")
        if not np.isfinite(waveform).all():
            raise ValueError("Nonfinite waveform")

        if waveform.size < self.n_fft:

            waveform = np.pad(
                waveform,
                (
                    0,
                    self.n_fft - waveform.size
                )
            )

        return self._extract_frames(waveform)

    def from_file(self, path):

        waveform, _ = load_audio(
            path,
            self.sample_rate
        )

        return self.extract(waveform)


class StreamingLogMel:

    def __init__(self, frontend):

        self.frontend = frontend

        self.reset()

    def reset(self):

        self.buffer = np.empty(
            0,
            dtype=np.float32
        )

        self.total_frames = 0

    def push(self, samples):

        samples = np.asarray(
            samples,
            dtype=np.float32
        ).reshape(-1)
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite waveform")

        self.buffer = np.concatenate([
            self.buffer,
            samples
        ])

        features = self.frontend._extract_frames(
            self.buffer
        )

        num_frames = len(features)

        if num_frames > 0:

            consumed = (
                num_frames
                * self.frontend.hop_length
            )

            self.buffer = self.buffer[
                consumed:
            ].copy()

            self.total_frames += num_frames

        return features

    def finish(self):

        # Match offline behavior for audio shorter
        # than a single analysis window.
        if (
            self.total_frames == 0
            and self.buffer.size > 0
        ):

            features = self.frontend.extract(
                self.buffer
            )

            self.reset()

            return features

        self.reset()

        return np.empty(
            (0, self.frontend.n_mels),
            dtype=np.float32
        )


def spec_augment(features):

    features = features.copy()

    num_frames, num_mels = features.shape

    fill_value = float(features.mean())

    # Frequency masking
    if np.random.random() < 0.5:

        width = np.random.randint(
            0,
            min(8, num_mels) + 1
        )

        if width > 0:

            start = np.random.randint(
                0,
                num_mels - width + 1
            )

            features[
                :,
                start:start + width
            ] = fill_value

    # Time masking
    if np.random.random() < 0.5:

        width = np.random.randint(
            0,
            min(15, num_frames) + 1
        )

        if width > 0:

            start = np.random.randint(
                0,
                num_frames - width + 1
            )

            features[
                start:start + width,
                :
            ] = fill_value

    return features
