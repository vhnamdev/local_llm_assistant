import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent

CONFIG_PATH = ROOT / "configs" / "ear_v1.json"

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_DIR = DATA_DIR / "manifests"
RECORDINGS_DIR = DATA_DIR / "recordings"

CHECKPOINT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
EXPORT_DIR = ROOT / "exported"


def load_config(path=CONFIG_PATH):

    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )


def resolve_path(path):

    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def create_directories():

    directories = [
        RAW_DIR,
        MANIFEST_DIR,
        RECORDINGS_DIR,
        CHECKPOINT_DIR,
        RESULT_DIR,
        EXPORT_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )