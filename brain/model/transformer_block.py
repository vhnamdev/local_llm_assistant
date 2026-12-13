
import torch
import torch.nn as nn

from model.config import ModelConfig
from model.attention import CausalSelfAttention
from model.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.norm1 = nn.LayerNorm(config.embedding_dim)

        self.attention = CausalSelfAttention(config)

        self.norm2 = nn.LayerNorm(config.embedding_dim)

        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x + self.attention(self.norm1(x))

        x = x + self.ffn(self.norm2(x))

        return x
