
"""NIMO V3e fine-tuning pipeline."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import random
import time

from collections import Counter
from functools import partial
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import (
    DataLoader,
    WeightedRandomSampler,
)

from data.instruction_dataset import (
    create_instruction_loader,
    InstructionDataset,
    collate_instruction,
    IGNORE_INDEX,
)

from model.config import ModelConfig

from tokenizer.bpe import load, encode

from data.action_codec_v3 import ActionCodec

from evaluation.action_metrics_v3 import (
    predict,
    summarize,
)

from data.prepare_nimo_v3 import read_rows


ROOT = Path(__file__).resolve().parent.parent


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def masked_loss(logits, labels):

    return F.cross_entropy(

        logits.reshape(
            -1,
            logits.size(-1),
        ),

        labels.reshape(-1),

        ignore_index=IGNORE_INDEX,

        reduction="sum",
    )


@torch.no_grad()
def evaluate(model, loader, device, bf16):

    model.eval()

    total_loss = 0

    total_tokens = 0

    for x, y in loader:

        x = x.to(device)

        y = y.to(device)

        n = int(
            (y != IGNORE_INDEX).sum().item()
        )

        if n == 0:

            raise ValueError(
                "Batch has no supervised tokens"
            )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=bf16,
        ):

            loss = masked_loss(
                model(x),
                y,
            )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite validation loss"
            )

        total_loss += loss.item()

        total_tokens += n

    return total_loss / total_tokens


def make_schedule(optimizer, steps, warmup):

    def scale(i):

        if i < warmup:

            return (i + 1) / warmup

        progress = min(
            1.0,
            (i - warmup)
            / max(
                1,
                steps - warmup - 1,
            ),
        )

        return (
            0.1
            + 0.9
            * (
                1 + math.cos(
                    math.pi * progress
                )
            )
            / 2
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        scale,
    )


def save_checkpoint(path, state):

    tmp = path.with_suffix(".tmp")

    torch.save(
        state,
        tmp,
    )

    tmp.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.005,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--dataset",
        choices=("nimo_v3e_byte",),
        default="nimo_v3e_byte",
    )

    parser.add_argument(
        "--model",
        default="model.nimo:NIMO",
        help="module:class",
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=(
            ROOT
            / "checkpoints/nimo_v3d_100epochs/best.pt"
        ),
    )

    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=65536,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.run_dir is None:

        args.run_dir = (
            ROOT / "checkpoints" / args.dataset
        )

    if (
        min(
            args.epochs,
            args.batch_size,
            args.patience,
            args.samples_per_epoch,
        ) < 1

        or not (
            math.isfinite(args.lr)
            and args.lr > 0
        )

        or not (
            math.isfinite(args.min_delta)
            and args.min_delta >= 0
        )

        or not 0 <= args.warmup_ratio < 1
    ):

        parser.error(
            "Invalid training settings"
        )

    device = torch.device(
        (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        if args.device == "auto"
        else args.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        parser.error("CUDA unavailable")

    bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    torch.manual_seed(args.seed)

    random.seed(args.seed)

    if device.type == "cuda":

        torch.cuda.manual_seed_all(
            args.seed
        )

    # Load dataset metadata.

    data_dir = (
        ROOT / "data/nimo_v3" / args.dataset
    )

    meta = json.loads(
        (data_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    tokenizer_path = (
        ROOT
        / "tokenizer"
        / meta["tokenizer_file"]
    )

    if (
        file_hash(tokenizer_path)
        != meta["tokenizer_sha256"]
    ):

        raise ValueError(
            "Tokenizer differs from tokenized dataset"
        )

    merges, vocab, specials = load(
        tokenizer_path
    )

    codec = ActionCodec(
        len(vocab) + len(specials),
        specials["<EOS>"],
    )

    if (
        codec.manifest != meta["action_tokens"]
        or codec.vocab_size != meta["vocab_size"]
    ):

        raise ValueError(
            "Action vocabulary mismatch"
        )

    val_rows = read_rows(
        data_dir / "val.jsonl"
    )

    config = ModelConfig(
        vocab_size=meta["vocab_size"],
        context_length=meta["context_length"],
    )

    pad = meta["special_tokens"]["<PAD>"]

    # Training dataset.

    train_ds = InstructionDataset(
        data_dir / "train.pt"
    )

    skill_ids = [

        next(
            token
            for token in row["labels"]
            if token != IGNORE_INDEX
        )

        for row in train_ds.rows
    ]

    counts = Counter(skill_ids)

    # Increase sampling probability for weak skills.

    priority = {
        "remember": 1.5,
        "find_object": 1.25,
        "move": 1.5,
        "no_action": 1.25,
        "stop": 1.5,
    }

    weights = [

        counts[skill] ** -0.75

        * priority.get(
            codec.reverse[skill][1],
            1.0,
        )

        for skill in skill_ids
    ]

    sampler = WeightedRandomSampler(
        weights,
        args.samples_per_epoch,
        replacement=True,
    )

    train_loader = DataLoader(

        train_ds,

        batch_size=args.batch_size,

        sampler=sampler,

        num_workers=0,

        collate_fn=partial(
            collate_instruction,
            pad_id=pad,
        ),
    )

    print(
        "Training class counts:",
        {
            codec.reverse[skill][1]: count
            for skill, count in counts.items()
        },
    )

    print(
        "Sampling: inverse frequency^0.75 "
        "+ targeted priority, with replacement"
    )

    print(
        "Samples per epoch:",
        args.samples_per_epoch,
    )

    val_loader = create_instruction_loader(

        data_dir / "val.pt",

        args.batch_size,

        pad,

        shuffle=False,
    )

    if not len(train_loader) or not len(val_loader):

        raise ValueError(
            "Empty loader"
        )

    # Initialize NIMO.

    module_name, class_name = args.model.split(
        ":",
        1,
    )

    module = importlib.import_module(
        module_name
    )

    model_class = getattr(
        module,
        class_name,
    )

    model = model_class(
        config
    ).to(device)

    # Warm-start from V3d.

    if not args.resume:

        init = torch.load(

            args.init_checkpoint,

            map_location="cpu",

            weights_only=True,
        )

        expected_fields = [

            (
                "config",
                asdict(config),
            ),

            (
                "model_class",
                args.model,
            ),

            (
                "tokenizer_sha256",
                meta["tokenizer_sha256"],
            ),

            (
                "action_tokens",
                codec.manifest,
            ),
        ]

        for field, expected in expected_fields:

            if init[field] != expected:

                raise ValueError(
                    f"Incompatible initialization checkpoint: {field}"
                )

        model.load_state_dict(
            init["model"],
            strict=True,
        )

        print(
            f"Initialized from {args.init_checkpoint} "
            f"(epoch {init['epoch']})"
        )

        del init

    # New optimizer for fine-tuning.

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=args.lr,

        betas=(0.9, 0.999),

        weight_decay=0.01,
    )

    steps = (
        args.epochs * len(train_loader)
    )

    warmup = int(
        steps * args.warmup_ratio
    )

    scheduler = make_schedule(
        optimizer,
        steps,
        warmup,
    )

    # Reproducibility metadata.

    signature = {

        "config": asdict(config),

        "model_class": args.model,

        "epochs": args.epochs,

        "batch_size": args.batch_size,

        "lr": args.lr,

        "warmup_ratio": args.warmup_ratio,

        "patience": args.patience,

        "min_delta": args.min_delta,

        "seed": args.seed,

        "device": device.type,

        "bf16": bf16,

        "selection": "macro_exact",

        "sampler": "inverse_0.75_priority_v1",

        "samples_per_epoch": args.samples_per_epoch,

        "init_checkpoint_sha256": file_hash(
            args.init_checkpoint
        ),

        "tokenizer_sha256": meta["tokenizer_sha256"],

        "data_sha256": {

            name: file_hash(data_dir / name)

            for name in (
                "train.pt",
                "val.pt",
                "val.jsonl",
                "metadata.json",
            )
        },
    }

    args.run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_path = args.run_dir / "best.pt"

    last_path = args.run_dir / "last.pt"

    csv_path = args.run_dir / "metrics.csv"

    start_epoch = 1

    best = -1.0

    anchor = -1.0

    bad = 0

    step = 0

    # Resume interrupted training.

    if args.resume:

        ck = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True,
        )

        if ck["signature"] != signature:

            raise ValueError(
                "Resume requires identical training settings and data"
            )

        model.load_state_dict(
            ck["model"]
        )

        optimizer.load_state_dict(
            ck["optimizer"]
        )

        scheduler.load_state_dict(
            ck["scheduler"]
        )

        start_epoch = ck["epoch"] + 1

        best = ck["best_macro_exact_rate"]

        anchor = ck["patience_anchor"]

        bad = ck["bad_epochs"]

        step = ck["global_step"]

        torch.set_rng_state(
            ck["torch_rng"]
        )

        random.setstate(
            ck["python_rng"]
        )

        if device.type == "cuda":

            torch.cuda.set_rng_state_all(
                ck["cuda_rng"]
            )

        if not best_path.exists():

            raise FileNotFoundError(
                best_path
            )

        with csv_path.open(
            newline=""
        ) as f:

            reader = csv.DictReader(f)

            fields = reader.fieldnames

            rows = [

                row for row in reader

                if int(row["epoch"]) < start_epoch
            ]

        with csv_path.open(
            "w",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields,
            )

            writer.writeheader()

            writer.writerows(rows)

    else:

        if any(
            path.exists()
            for path in (
                best_path,
                last_path,
                csv_path,
            )
        ):

            raise FileExistsError(
                "Run directory already contains results; "
                "use --resume or a new --run-dir"
            )

        with csv_path.open(
            "w",
            newline="",
        ) as f:

            csv.writer(f).writerow([

                "epoch",

                "train_loss",

                "val_loss",

                "val_perplexity",

                "lr",

                "seconds",

                "val_exact_rate",

                "val_skill_rate",

                "val_macro_exact_rate",

                "best_macro_exact_rate",
            ])

    print(
        f"Device: {device} | "
        f"BF16: {bf16} | "
        f"Parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print(
        f"Train batches: {len(train_loader)} | "
        f"Max steps: {steps} | "
        f"Warmup steps: {warmup}"
    )

    print(
        f"Run directory: {args.run_dir}"
    )

    if bad >= args.patience:

        print(
            "Already early-stopped; "
            "use a fresh run for new settings."
        )

        return

    # Main training loop.

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):

        t0 = time.perf_counter()

        model.train()

        total_loss = 0

        total_tokens = 0

        for batch, (x, y) in enumerate(
            train_loader,
            1,
        ):

            x = x.to(device)

            y = y.to(device)

            n = int(
                (y != IGNORE_INDEX).sum().item()
            )

            if n == 0:

                raise ValueError(
                    "Batch has no supervised tokens"
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            used_lr = optimizer.param_groups[0]["lr"]

            with torch.autocast(

                device_type=device.type,

                dtype=torch.bfloat16,

                enabled=bf16,
            ):

                logits = model(x)

                loss_sum = masked_loss(
                    logits,
                    y,
                )

                loss = loss_sum / n

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                1.0,

                error_if_nonfinite=True,
            )

            optimizer.step()

            scheduler.step()

            step += 1

            total_loss += loss_sum.item()

            total_tokens += n

            if (

                batch == 1

                or batch % 20 == 0

                or batch == len(train_loader)
            ):

                print(

                    f"Epoch {epoch}/{args.epochs} | "

                    f"Step {batch}/{len(train_loader)} | "

                    f"Loss {loss.item():.4f} | "

                    f"LR {used_lr:.3e}"
                )

        train_loss = (
            total_loss / total_tokens
        )

        # Teacher-forced validation loss.

        val = evaluate(
            model,
            val_loader,
            device,
            bf16,
        )

        # Autoregressive action evaluation.

        predictions = predict(

            model,

            val_rows,

            codec,

            merges,

            specials,

            encode,

            device,

            constrained=True,
        )

        metrics = summarize(
            val_rows,
            predictions,
        )

        exact = metrics["exact_rate"]

        macro = (
            sum(
                correct / count
                for correct, count
                in metrics["per_skill"].values()
            )
            / len(metrics["per_skill"])
        )

        improved = macro > best

        if improved:

            best = macro

        # Early stopping.

        if macro > anchor + args.min_delta:

            anchor = macro

            bad = 0

        else:

            bad += 1

        ppl = (
            math.exp(val)
            if val < 700
            else float("inf")
        )

        elapsed = (
            time.perf_counter() - t0
        )

        common = {

            "model": model.state_dict(),

            "config": asdict(config),

            "model_class": args.model,

            "tokenizer_file": meta["tokenizer_file"],

            "tokenizer_sha256": meta["tokenizer_sha256"],

            "epoch": epoch,

            "val_loss": val,

            "val_exact_rate": exact,

            "val_macro_exact_rate": macro,

            "val_skill_rate": (
                metrics["skill"] / len(val_rows)
            ),

            "action_tokens": codec.manifest,

            "dataset": args.dataset,

            "init_checkpoint_sha256": (
                signature["init_checkpoint_sha256"]
            ),

            "metadata_sha256": file_hash(
                data_dir / "metadata.json"
            ),

            "val_jsonl_sha256": file_hash(
                data_dir / "val.jsonl"
            ),
        }

        if improved:

            save_checkpoint(
                best_path,
                common,
            )

        # Log training metrics.

        with csv_path.open(
            "a",
            newline="",
        ) as f:

            csv.writer(f).writerow([

                epoch,

                train_loss,

                val,

                ppl,

                used_lr,

                elapsed,

                exact,

                metrics["skill"] / len(val_rows),

                macro,

                best,
            ])

        # Save resumable checkpoint.

        save_checkpoint(

            last_path,

            {
                **common,

                "optimizer": optimizer.state_dict(),

                "scheduler": scheduler.state_dict(),

                "signature": signature,

                "global_step": step,

                "best_macro_exact_rate": best,

                "patience_anchor": anchor,

                "bad_epochs": bad,

                "torch_rng": torch.get_rng_state(),

                "python_rng": random.getstate(),

                "cuda_rng": (
                    torch.cuda.get_rng_state_all()
                    if device.type == "cuda"
                    else []
                ),
            },
        )

        print(

            f"Epoch {epoch} | "

            f"Train loss: {train_loss:.4f} | "

            f"Val loss: {val:.4f} | "

            f"Val PPL: {ppl:.2f} | "

            f"Time: {elapsed:.2f}s"
        )

        print(

            f"Val skill: {metrics['skill']}/{len(val_rows)} | "

            f"Val exact: {exact:.2%} | "

            f"Val macro: {macro:.2%} | "

            f"Best macro: {best:.2%} | "

            f"Patience: {bad}/{args.patience}"

            + (" | Saved best.pt" if improved else "")
        )

        if bad >= args.patience:

            print(
                "Early stopping: no sufficient improvement."
            )

            break

    best_ck = torch.load(

        best_path,

        map_location="cpu",

        weights_only=True,
    )

    print(

        f"Best epoch: {best_ck['epoch']} | "

        f"Best macro exact: "
        f"{best_ck['val_macro_exact_rate']:.2%} | "

        f"Micro exact: "
        f"{best_ck['val_exact_rate']:.2%} | "

        f"Val loss: "
        f"{best_ck['val_loss']:.6f}"
    )

    print(
        f"Best checkpoint: {best_path}"
    )


if __name__ == "__main__":

    main()
