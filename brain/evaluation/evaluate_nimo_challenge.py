
"""NIMO V3e synthetic challenge evaluation."""

import argparse
import hashlib
import importlib
import json

from pathlib import Path

import torch

from tokenizer.bpe import load, encode

from model.config import ModelConfig

from data.action_codec_v3 import ActionCodec

from data.generators.generate_nimo_v2 import validate

from evaluation.action_metrics_v3 import (
    predict,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="auto",
    )

    args = parser.parse_args()

    device = torch.device(
        (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        if args.device == "auto"
        else args.device
    )

    data = ROOT / "data/nimo_v3e"

    path = data / "challenge.jsonl"

    manifest = json.loads(
        (data / "generation_stats.json").read_text()
    )

    if (
        digest(path)
        != manifest["sha256"]["challenge"]
    ):

        raise ValueError(
            "Challenge changed after generation"
        )

    rows = [

        json.loads(line)

        for line in path.read_text().splitlines()

        if line.strip()
    ]

    for row in rows:

        validate(row)

    checkpoint = torch.load(

        args.checkpoint,

        map_location="cpu",

        weights_only=True,
    )

    tokenizer_path = (

        ROOT

        / "tokenizer"

        / checkpoint["tokenizer_file"]
    )

    if (
        digest(tokenizer_path)
        != checkpoint["tokenizer_sha256"]
    ):

        raise ValueError(
            "Tokenizer hash mismatch"
        )

    merges, vocab, specials = load(
        tokenizer_path
    )

    codec = ActionCodec(

        len(vocab) + len(specials),

        specials["<EOS>"],
    )

    if (

        codec.manifest != checkpoint["action_tokens"]

        or codec.vocab_size
        != checkpoint["config"]["vocab_size"]
    ):

        raise ValueError(
            "Action vocabulary mismatch"
        )

    module_name, class_name = (
        checkpoint["model_class"].split(":", 1)
    )

    module = importlib.import_module(
        module_name
    )

    model_class = getattr(
        module,
        class_name,
    )

    config = ModelConfig(
        **checkpoint["config"]
    )

    model = model_class(
        config
    ).to(device)

    model.load_state_dict(

        checkpoint["model"],

        strict=True,
    )

    predictions = predict(

        model,

        rows,

        codec,

        merges,

        specials,

        encode,

        device,

        constrained=True,
    )

    stats = summarize(
        rows,
        predictions,
    )

    print(

        "Synthetic challenge only |",

        len(rows),

        "rows |",

        manifest["challenge_utterances"],

        "distinct utterances",
    )

    print(

        "Checkpoint:",

        args.checkpoint,

        "| Epoch:",

        checkpoint["epoch"],
    )

    for name in (
        "valid",
        "skill",
        "exact",
    ):

        print(

            f"{name}: "

            f"{stats[name]}/{len(rows)} "

            f"({stats[name] / len(rows):.2%})"
        )

    macro = (

        sum(
            correct / count
            for correct, count
            in stats["per_skill"].values()
        )

        / len(stats["per_skill"])
    )

    print(
        "Macro exact:",
        f"{macro:.2%}",
    )

    print(
        "Per-skill exact:",
        stats["per_skill"],
    )

    print(
        "Unexpected non-no_action:",
        stats["non_no_action_on_no_action"],
    )

    print(
        "Arm skill while unavailable:",
        stats["unavailable_arm_predictions"],
    )


if __name__ == "__main__":

    main()
