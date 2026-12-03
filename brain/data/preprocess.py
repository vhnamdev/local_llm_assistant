from pathlib import Path
import unicodedata

BASE_DIR = Path(__file__).resolve().parent

RAW_PATH = BASE_DIR/"raw"/"shakespeare.txt"

PROCESSED_DIR = BASE_DIR/"processed"

TRAIN_RATIO = 0.90
VAL_RATIO = 0.05

def clean_text(text:str) -> str:

    text = unicodedata.normalize("NFC",text)

    text = text.replace("\r\n","\n")
    text = text.replace("\r","\n")
    text = text.replace("\x00","")

    return text.strip()

def split_dataset(text:str):

    lines = text.splitlines(keepends=True)

    n = len(lines)

    train_end = int(n * TRAIN_RATIO)

    val_end = train_end + int(n * VAL_RATIO)

    train = "".join(lines[:train_end])

    val = "".join(lines[train_end:val_end])

    test = "".join(lines[val_end:])

    return train,val,test

def main():

    text = RAW_PATH.read_text(encoding="utf-8")

    print(f"Raw characters: {len(text):,}")

    text = clean_text(text)

    print(f"Cleaned characters: {len(text):,}")

    train, val, test = split_dataset(text=text)

    PROCESSED_DIR.mkdir(parents=True,exist_ok=True)

    datasets = {
        "train.txt":train,
        "val.txt":val,
        "test.txt":test
    }

    for filename, content in datasets.items():

        path = PROCESSED_DIR / filename

        path.write_text(content, encoding="utf-8")

        print(f"{filename}: {len(content):,} characters")

    print("Preprocessing completed")

if __name__ == "__main__":
    main()