
import argparse
import math
import time

from pathlib import Path
from dataclasses import asdict

import torch
import torch.nn.functional as F

from tokenizer.bpe import load
from data.dataset import create_dataloader
from model.config import ModelConfig
from model.nimo import NIMO


ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def evaluate(model, loader, device, use_bf16):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16
        ):

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()

    return total_loss / total_tokens


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=10
    )

    parser.add_argument(
        "--batch-size", type=int, default=16
    )

    parser.add_argument(
        "--lr", type=float, default=3e-4
    )

    parser.add_argument(
        "--vocab-size", type=int, default=4096
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("Invalid training configuration")

    torch.manual_seed(42)

    # 1. Select training device

    device_name = args.device

    if device_name == "auto":

        device_name = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if device_name == "cuda" and not torch.cuda.is_available():

        raise RuntimeError("CUDA is not available")

    device = torch.device(device_name)

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    print("Training device:", device)

    print(
        "Precision:",
        "BF16 autocast" if use_bf16 else "FP32"
    )

    # 2. Load tokenizer

    tokenizer_path = (
        ROOT / "tokenizer"
        / f"tokenizer_{args.vocab_size}.json"
    )

    _, vocab, special_tokens = load(tokenizer_path)

    config = ModelConfig(
        vocab_size=len(vocab) + len(special_tokens)
    )

    # 3. Create DataLoaders

    train_loader = create_dataloader(
        path=ROOT / "data/tokenized/train.pt",
        batch_size=args.batch_size,
        context_length=config.context_length,
        stride=config.context_length,
        shuffle=True,
        drop_last=False
    )

    val_loader = create_dataloader(
        path=ROOT / "data/tokenized/val.pt",
        batch_size=args.batch_size,
        context_length=config.context_length,
        stride=config.context_length,
        shuffle=False,
        drop_last=False
    )

    # 4. Initialize NIMO model

    model = NIMO(config).to(device)

    num_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parameters: {num_params:,}")
    print("Training batches:", len(train_loader))

    # 5. Initialize optimizer

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.01
    )

    # 6. Prepare checkpoint directory

    checkpoint_dir = ROOT / "checkpoints"

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_val_loss = float("inf")

    # 7. Training loop

    for epoch in range(1, args.epochs + 1):

        model.train()

        total_loss = 0.0
        total_tokens = 0

        start = time.perf_counter()

        for step, (x, y) in enumerate(
            train_loader,
            start=1
        ):

            # Move current batch to GPU

            x = x.to(device)
            y = y.to(device)

            # Clear old gradients

            optimizer.zero_grad(set_to_none=True)

            # Forward propagation

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16
            ):

                logits = model(x)

                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

            if not torch.isfinite(loss):

                raise RuntimeError("Non-finite training loss")

            # Backpropagation

            loss.backward()

            # Gradient clipping

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True
            )

            # Update weights

            optimizer.step()

            # Track training loss

            total_loss += loss.item() * y.numel()

            total_tokens += y.numel()

            if step % 10 == 0 or step == 1:

                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        # End of epoch

        train_loss = total_loss / total_tokens

        val_loss = evaluate(
            model,
            val_loader,
            device,
            use_bf16
        )

        elapsed = time.perf_counter() - start

        print("\n" + "=" * 50)

        print(f"Epoch: {epoch}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss: {val_loss:.4f}")
        print(f"Val perplexity: {math.exp(val_loss):.2f}")
        print(f"Epoch time: {elapsed:.2f}s")

        # Save the best model

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "config": asdict(config),
                    "model": model.state_dict(),
                    "tokenizer_file": tokenizer_path.name,
                    "epoch": epoch,
                    "val_loss": val_loss
                },
                checkpoint_dir / "best_model.pt"
            )

            print("Best checkpoint saved.")

        print("=" * 50 + "\n")

    print("Training completed.")


if __name__ == "__main__":

    main()
