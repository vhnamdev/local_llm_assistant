from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:

    vocab_size: int

    context_length: int = 256

    embedding_dim: int = 256

    num_heads: int = 8

    num_layers: int = 6

    ffn_hidden_dim: int = 1024

    dropout: float = 0.1

    def __post_init__(self):

        if self.vocab_size <= 0:
            raise ValueError("Vocabulary size must be positive")

        if self.context_length <= 0:
            raise ValueError("Context length must be positive")

        if self.embedding_dim <= 0:
            raise ValueError("Embedding dimension must be positive")

        if self.num_heads <= 0:
            raise ValueError("Number of heads must be positive")

        if self.num_layers <= 0:
            raise ValueError("Number of layers must be positive")

        if self.ffn_hidden_dim <= 0:
            raise ValueError("FFN dimension must be positive")

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by num_heads"
            )

        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:

        return self.embedding_dim // self.num_heads