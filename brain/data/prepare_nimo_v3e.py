
"""NIMO V3e token preparation."""

import argparse
import hashlib
import json

from pathlib import Path

import torch

from tokenizer.bpe import load, encode, decode

from data.action_codec_v3 import (
    ActionCodec,
    make_record,
    make_prefix,
)

from data.generators.generate_nimo_v2 import validate

from data.instruction_dataset import (
    IGNORE_INDEX,
    format_sample,
)


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tokenizer",
        choices=("byte",),
        default="byte",
    )

    args = parser.parse_args()

    dataset = "nimo_v3e_" + args.tokenizer

    source = ROOT / "data/nimo_v3e"

    out = ROOT / "data/nimo_v3" / dataset

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    tokenizer_path = (
        ROOT / "tokenizer/nimo_v3b_byte.json"
    )

    merges, vocab, specials = load(
        tokenizer_path
    )

    codec = ActionCodec(
        len(vocab) + len(specials),
        specials["<EOS>"],
    )

    metadata = {
        "vocab_size": codec.vocab_size,
        "context_length": 256,

        "tokenizer_file": tokenizer_path.name,

        "tokenizer_sha256": hashlib.sha256(
            tokenizer_path.read_bytes()
        ).hexdigest(),

        "special_tokens": specials,

        "action_tokens": codec.manifest,

        "dataset": dataset,

        "splits": {},
    }

    # Challenge and test must not enter training.

    for split in ("train", "val"):

        rows = read_rows(
            source / f"{split}.jsonl"
        )

        records = []

        for row in rows:

            validate(row)

            prefix = make_prefix(
                row,
                merges,
                specials,
                encode,
            )

            assert all(
                0 <= token < len(vocab) + len(specials)
                for token in prefix
            )

            assert decode(
                prefix[1:],
                vocab,
            ) == format_sample(row)[0]

            record = make_record(
                row,
                codec,
                merges,
                specials,
                encode,
            )

            assert [
                token
                for token in record["labels"]
                if token != IGNORE_INDEX
            ] == codec.encode_action(
                row["target"]
            )

            assert all(
                y == x or y == IGNORE_INDEX
                for y, x in zip(
                    record["labels"][:-1],
                    record["input_ids"][1:],
                )
            )

            records.append(record)

        torch.save(
            records,
            out / f"{split}.pt",
        )

        # Keep an exact snapshot for evaluation.

        (out / f"{split}.jsonl").write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )

        metadata["splits"][split] = {

            "samples": len(records),

            "supervised_tokens": sum(
                sum(
                    token != IGNORE_INDEX
                    for token in record["labels"]
                )
                for record in records
            ),

            "max_sequence_length": max(
                len(record["input_ids"])
                for record in records
            ),
        }

        print(
            split,
            metadata["splits"][split],
        )

    (out / "metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Base vocabulary:",
        len(vocab) + len(specials),
    )

    print(
        "Action tokens:",
        len(codec.ids),
    )

    print(
        "Total vocabulary:",
        codec.vocab_size,
    )

    print(
        "Compact dataset alignment + action roundtrip: PASS"
    )

    print(
        "Output:",
        out,
    )


if __name__ == "__main__":

    main()
