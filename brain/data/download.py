from pathlib import Path
from urllib.request import urlretrieve

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "raw"

DATASET_URL = (
               "https://raw.githubusercontent.com/"
               "karpathy/char-rnn/master/"
               "data/tinyshakespeare/input.txt"
               )

DATASET_PATH = RAW_DIR / "shakespeare.txt"

def download_dataset():
    RAW_DIR.mkdir(parents=True,exist_ok=True)
    if DATASET_PATH.exists():
        print("Dataset already exists.")
        return

    print("Downloading dataset...")

    urlretrieve(DATASET_URL, DATASET_PATH)

    print(f"Dataset saved to: {DATASET_PATH}")
if __name__ == "__main__":
    download_dataset()
    print("Download success")