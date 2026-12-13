
import torch
import torch.nn as nn

from model.config import ModelConfig


class FeedForward(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.fc1 = nn.Linear(
            config.embedding_dim,
            config.ffn_hidden_dim
        )

        self.activation = nn.GELU()

        self.fc2 = nn.Linear(
            config.ffn_hidden_dim,
            config.embedding_dim
        )

        self.dropout = nn.Dropout(config.dropout)

        for layer in (self.fc1, self.fc2):

            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=0.02
            )

            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.fc1(x)

        x = self.activation(x)

        x = self.fc2(x)

        return self.dropout(x)

if __name__ == "__main__":

    config = ModelConfig(vocab_size=4096)

    model = FeedForward(config)

    x = torch.randn(2, 8, config.embedding_dim)

    y = model(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    y.square().mean().backward()

    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    num_params = sum(
        p.numel() for p in model.parameters()
    )

    assert num_params == 525568

    print("Input:", x.shape)
    print("Output:", y.shape)
    print("Parameters:", num_params)
    print("FFN tests passed.")