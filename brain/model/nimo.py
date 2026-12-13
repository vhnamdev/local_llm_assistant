
import torch
import torch.nn as nn

from model.config import ModelConfig
from model.embedding import InputEmbedding
from model.transformer_block import TransformerBlock


class NIMO(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config

        self.embedding = InputEmbedding(config)

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Weight tying
        self.lm_head.weight = (
            self.embedding.token_embedding.weight
        )

    def forward(
        self,
        token_ids: torch.Tensor
    ) -> torch.Tensor:

        x = self.embedding(token_ids)

        for block in self.blocks:

            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    config = ModelConfig(vocab_size=4096)

    model = NIMO(config).to(device)

    model.eval()

    x = torch.randint(
        0,
        config.vocab_size,
        (2, 16),
        device=device
    )

    with torch.no_grad():

        logits = model(x)

        changed = x.clone()

        changed[:, 8:] = (
            changed[:, 8:] + 1
        ) % config.vocab_size

        changed_logits = model(changed)

    assert logits.shape == (2, 16, 4096)
    assert torch.isfinite(logits).all()

    torch.testing.assert_close(
        logits[:, :8],
        changed_logits[:, :8],
        atol=1e-5,
        rtol=1e-4
    )

    assert (
        model.lm_head.weight
        is model.embedding.token_embedding.weight
    )

    num_params = sum(
        p.numel() for p in model.parameters()
    )

    assert num_params == 5847040

    model.train()

    loss = model(x).square().mean()

    loss.backward()

    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    print("Device:", device)
    print("Input:", x.shape)
    print("Logits:", logits.shape)
    print(f"Parameters: {num_params:,}")
    print("Weight tying: PASS")
    print("Causal test: PASS")
    print("Gradient test: PASS")
    print("NIMO model test passed.")
