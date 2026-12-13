import json
from pathlib import Path

import soundfile as sf

from tqdm import tqdm

from .config import (
    ROOT,
    RAW_DIR,
    MANIFEST_DIR,
    load_config,
    create_directories
)

from .text_codec import (
    normalize_text,
    encode,
    ctc_required_frames
)


SPLITS = {
    "train": "train-clean-100",
    "val": "dev-clean",
    "test": "test-clean"
}


def prepare_split(split, folder, config):

    dataset_dir = (
        RAW_DIR
        / "LibriSpeech"
        / folder
    )

    if not dataset_dir.exists():

        raise FileNotFoundError(
            dataset_dir
        )

    audio_config = config["audio"]
    model_config = config["model"]

    sample_rate = audio_config["sample_rate"]
    n_fft = audio_config["n_fft"]
    hop_length = audio_config["hop_length"]
    stride = model_config["cnn_stride"]

    transcript_files = sorted(
        dataset_dir.rglob("*.trans.txt")
    )

    if not transcript_files:
        raise RuntimeError(
            f"No transcripts: {dataset_dir}"
        )

    manifest_path = (
        MANIFEST_DIR / f"{split}.jsonl"
    )

    count = 0
    rejected = 0
    total_duration = 0.0
    max_duration = 0.0

    with manifest_path.open(
        "x",
        encoding="utf-8"
    ) as output:

        for transcript_path in tqdm(
            transcript_files,
            desc=f"Preparing {split}"
        ):

            lines = transcript_path.read_text(
                encoding="utf-8"
            ).splitlines()

            for line in lines:

                if not line.strip():
                    continue

                audio_id, text = (
                    line.strip().split(" ", 1)
                )

                audio_path = (
                    transcript_path.parent
                    / f"{audio_id}.flac"
                )

                if not audio_path.exists():
                    raise FileNotFoundError(
                        audio_path
                    )

                text = normalize_text(text)

                if not text:

                    rejected += 1
                    continue

                info = sf.info(audio_path)

                if info.samplerate != sample_rate:
                    raise ValueError(
                        f"Unexpected sample rate: "
                        f"{audio_path}"
                    )

                duration = (
                    info.frames
                    / info.samplerate
                )

                num_frames = max(
                    1,
                    (
                        info.frames - n_fft
                    ) // hop_length + 1
                )

                output_frames = (
                    num_frames + stride - 1
                ) // stride

                target_ids = encode(text)

                required = ctc_required_frames(
                    target_ids
                )

                if required > output_frames:

                    rejected += 1

                    print(
                        f"Rejected CTC sample: "
                        f"{audio_id}"
                    )

                    continue

                sample = {
                    "id": audio_id,
                    "audio": audio_path.relative_to(
                        ROOT
                    ).as_posix(),
                    "text": text,
                    "speaker_id": audio_id.split("-")[0],
                    "sample_rate": info.samplerate,
                    "num_samples": info.frames,
                    "duration": round(duration, 4)
                }

                output.write(
                    json.dumps(
                        sample,
                        ensure_ascii=False
                    ) + "\n"
                )

                count += 1

                total_duration += duration

                max_duration = max(
                    max_duration,
                    duration
                )

    if count == 0:
        raise RuntimeError(
            f"No valid samples for {split}"
        )

    print()
    print("=" * 50)
    print(f"Split: {split}")
    print(f"Samples: {count:,}")
    print(f"Rejected: {rejected:,}")
    print(
        f"Total hours: "
        f"{total_duration / 3600:.2f}"
    )
    print(f"Max duration: {max_duration:.2f}s")
    print(f"Manifest: {manifest_path}")


def main():

    create_directories()

    config = load_config()

    for split, folder in SPLITS.items():

        prepare_split(
            split,
            folder,
            config
        )


if __name__ == "__main__":
    main()
