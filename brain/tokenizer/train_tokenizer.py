import argparse
import time
from pathlib import Path

from bpe import train, encode, decode, save, load


BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = (
    BASE_DIR.parent / "data" / "processed" / "train.txt"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=512
    )

    args = parser.parse_args()

    vocab_size = args.vocab_size

    if vocab_size < 259:
        raise ValueError("Vocabulary size must be at least 259")

    output_path = BASE_DIR / f"tokenizer_{vocab_size}.json"

    text = TRAIN_PATH.read_text(encoding="utf-8")

    num_bytes = len(text.encode("utf-8"))

    print(f"Training characters: {len(text):,}")

    print(f"Training bytes: {num_bytes:,}")

    print(f"Target vocab size: {vocab_size}")

    start_time = time.perf_counter()

    ids, merges, vocab = train(
        text=text,
        vocab_size=vocab_size - 3
    )

    elapsed_time = time.perf_counter() - start_time

    special_tokens = {
        "<BOS>": len(vocab),
        "<EOS>": len(vocab) + 1,
        "<PAD>": len(vocab) + 2
    }

    save(output_path, merges, special_tokens)

    loaded_merges, loaded_vocab, loaded_special = load(
        output_path
    )

    assert merges == loaded_merges
    assert vocab == loaded_vocab
    assert special_tokens == loaded_special

    test_text = "Hello, I am a language model."

    encoded = encode(test_text, loaded_merges)

    decoded = decode(encoded, loaded_vocab)

    assert test_text == decoded

    print("\n" + "=" * 50)

    print("TOKENIZER TRAINING COMPLETED")

    print(f"Actual vocab size: {len(vocab) + len(special_tokens)}")

    print(f"Training tokens: {len(ids):,}")

    print(f"Compression ratio: {num_bytes / len(ids):.2f}x")

    print(f"Training time: {elapsed_time:.2f} seconds")

    print(f"Saved to: {output_path}")

    print("\nSample text:", test_text)

    print("Encoded:", encoded)

    print("Decoded:", decoded)


if __name__ == "__main__":
    main()
