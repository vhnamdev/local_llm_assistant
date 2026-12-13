
import torch
import torch.nn as nn

from model.config import ModelConfig


class CausalSelfAttention(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.context_length = config.context_length

        C = config.embedding_dim

        # Query, Key, Value projections

        self.q_proj = nn.Linear(C, C, bias=False)

        self.k_proj = nn.Linear(C, C, bias=False)

        self.v_proj = nn.Linear(C, C, bias=False)

        # Output projection

        self.out_proj = nn.Linear(C, C, bias=False)

        # Dropout

        self.attn_dropout = nn.Dropout(config.dropout)

        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal attention mask

        mask = torch.tril(
            torch.ones(
                self.context_length,
                self.context_length,
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "causal_mask",
            mask,
            persistent=False
        )

        # Initialize projection weights

        for layer in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.out_proj
        ):

            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=0.02
            )


    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:

        B, T, C = x.shape

        if not 0 < T <= self.context_length:
            raise ValueError("Invalid sequence length")

        if C != self.num_heads * self.head_dim:
            raise ValueError("Invalid embedding dimension")

        # Query, Key, Value projections
        # [B, T, C] -> [B, H, T, D]

        q = self.q_proj(x).reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention
        # [B, H, T, T]

        scores = (
            q @ k.transpose(-2, -1)
        ) * (self.head_dim ** -0.5)

        # Apply causal mask

        scores = scores.masked_fill(
            ~self.causal_mask[:T, :T],
            float("-inf")
        )

        # Normalize attention scores

        weights = torch.softmax(
            scores,
            dim=-1
        )

        weights = self.attn_dropout(weights)

        # Weighted sum of Value
        # [B, H, T, D]

        out = weights @ v

        # Concatenate attention heads
        # [B, T, C]

        out = out.transpose(1, 2).contiguous().view(
            B, T, C
        )

        # Output projection

        out = self.out_proj(out)

        return self.resid_dropout(out)
