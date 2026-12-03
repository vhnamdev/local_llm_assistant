from pathlib import Path

import torch

from model.config import ModelConfig
from model.embedding import InputEmbedding
from data.dataset import create_dataloader
from tokenizer.bpe import load


BASE_DIR = Path(__file__).resolve().parent.parent


def main():

    tokenizer_path = (
        BASE_DIR / "tokenizer" / "tokenizer_4096.json"
    )

    _, vocab, special_tokens = load(tokenizer_path)

    config = ModelConfig(
        vocab_size=len(vocab) + len(special_tokens)
    )

    train_path = (
        BASE_DIR / "data" / "tokenized" / "train.pt"
    )

    train_loader = create_dataloader(
        path=train_path,
        batch_size=16,
        context_length=config.context_length,
        stride=1,
        shuffle=True,
        drop_last=True
    )

    embedding = InputEmbedding(config)

    embedding.eval()

    x, y = next(iter(train_loader))

    assert x.min().item() >= 0

    assert x.max().item() < config.vocab_size

    with torch.no_grad():

        output = embedding(x)

    assert output.shape == (
        x.shape[0],
        x.shape[1],
        config.embedding_dim
    )

    print("Input shape:", x.shape)

    print("Target shape:", y.shape)

    print("Embedding shape:", output.shape)

    print("Vocabulary size:", config.vocab_size)

    print("First token ID:", x[0, 0].item())

    print("First embedding vector:")

    print(output[0, 0, :10])

    print("Integration test passed.")


if __name__ == "__main__":
    main()
