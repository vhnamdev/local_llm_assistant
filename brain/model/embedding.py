import torch
import torch.nn as nn

from model.config import ModelConfig


class InputEmbedding(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            num_embeddings=config.context_length,
            embedding_dim=config.embedding_dim
        )

        self.dropout = nn.Dropout(config.dropout)

        self.reset_parameters()

    def reset_parameters(self):

        nn.init.normal_(
            self.token_embedding.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.normal_(
            self.position_embedding.weight,
            mean=0.0,
            std=0.02
        )

    def forward(
        self,
        token_ids: torch.Tensor
    ) -> torch.Tensor:

        if token_ids.ndim != 2:
            raise ValueError("Expected input shape [B, T]")

        if token_ids.dtype != torch.long:
            raise ValueError("Token IDs must be torch.long")

        T = token_ids.shape[1]

        if T == 0 or T > self.config.context_length:
            raise ValueError("Invalid sequence length")

        token_emb = self.token_embedding(token_ids)

        positions = torch.arange(
            T,
            device=token_ids.device
        )

        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        x = self.dropout(x)

        return x

if __name__ == "__main__":

    torch.manual_seed(42)

    config = ModelConfig(
        vocab_size=4096
    )

    embedding = InputEmbedding(config)

    token_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(16, 256),
        dtype=torch.long
    )

    output = embedding(token_ids)

    num_params = sum(
        p.numel()
        for p in embedding.parameters()
        if p.requires_grad
    )

    expected_params = (
        config.vocab_size * config.embedding_dim
        + config.context_length * config.embedding_dim
    )

    assert output.shape == (16, 256, 256)

    assert num_params == expected_params

    assert torch.isfinite(output).all()

    print("Model configuration:", config)

    print("Head dimension:", config.head_dim)

    print("Input shape:", token_ids.shape)

    print("Output shape:", output.shape)

    print("Output dtype:", output.dtype)

    print(
        "Token embedding shape:",
        embedding.token_embedding.weight.shape
    )

    print(
        "Position embedding shape:",
        embedding.position_embedding.weight.shape
    )

    print(f"Total parameters: {num_params:,}")

    print("All embedding tests passed.")