
import argparse
from pathlib import Path

import torch

from tokenizer.bpe import load, encode, decode


BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "processed"

TOKENIZED_DIR = BASE_DIR / "tokenized"

TOKENIZER_DIR = BASE_DIR.parent / "tokenizer"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=4096
    )

    args = parser.parse_args()

    tokenizer_path = (
        TOKENIZER_DIR / f"tokenizer_{args.vocab_size}.json"
    )

    merges, vocab, special_tokens = load(tokenizer_path)

    TOKENIZED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split in ("train", "val", "test"):

        input_path = PROCESSED_DIR / f"{split}.txt"

        output_path = TOKENIZED_DIR / f"{split}.pt"

        text = input_path.read_text(encoding="utf-8")

        print(f"\nTokenizing {split} dataset...")

        ids = encode(text, merges)

        assert decode(ids, vocab) == text

        ids = [
            special_tokens["<BOS>"],
            *ids,
            special_tokens["<EOS>"]
        ]

        tokens = torch.tensor(
            ids,
            dtype=torch.long
        )

        torch.save(tokens, output_path)

        print(f"Characters: {len(text):,}")
        print(f"Tokens: {tokens.numel():,}")
        print(f"Tensor shape: {tokens.shape}")
        print(f"Data type: {tokens.dtype}")
        print(f"Saved to: {output_path}")

    print("\nTokenization completed.")


if __name__ == "__main__":
    main()
