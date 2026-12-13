import torch
import torch.nn as nn

from .config import load_config


class NimoASR(nn.Module):

    def __init__(self, config=None):

        super().__init__()

        config = config or load_config()

        audio_config = config["audio"]
        model_config = config["model"]

        self.n_mels = audio_config["n_mels"]

        self.channels = model_config["cnn_channels"]
        self.kernel_size = model_config["cnn_kernel_size"]
        self.stride = model_config["cnn_stride"]

        self.hidden_size = model_config["hidden_size"]
        self.num_layers = model_config["num_layers"]
        self.dropout = model_config["dropout"]

        self.vocab_size = model_config["vocab_size"]

        self.history_size = (
            self.kernel_size - 1
        )

        if self.stride != 2:
            raise ValueError(
                "V1 streaming requires stride=2"
            )

        # Causal convolution
        self.conv = nn.Conv1d(
            in_channels=self.n_mels,
            out_channels=self.channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=0
        )

        self.norm = nn.LayerNorm(
            self.channels
        )

        self.activation = nn.ReLU()

        # Unidirectional GRU
        self.gru = nn.GRU(
            input_size=self.channels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=(
                self.dropout
                if self.num_layers > 1
                else 0.0
            ),
            bidirectional=False
        )

        self.classifier = nn.Linear(
            self.hidden_size,
            self.vocab_size
        )

    def initial_state(self, features):

        batch_size = features.shape[0]

        history = features.new_zeros(
            batch_size,
            self.history_size,
            self.n_mels
        )

        hidden = features.new_zeros(
            self.num_layers,
            batch_size,
            self.hidden_size
        )

        return history, hidden

    def step(
        self,
        features,
        history,
        hidden
    ):

        # features: [B, T, 80]
        # history:  [B, 4, 80]
        # hidden:   [4, B, 384]

        combined = torch.cat(
            [history, features],
            dim=1
        )

        if combined.shape[1] < self.kernel_size:
            return features.new_empty(features.shape[0], 0, self.vocab_size), combined, hidden

        # [B, T + 4, 80]
        # -> [B, 80, T + 4]
        x = combined.transpose(1, 2)

        # [B, 128, ceil(T / 2)]
        x = self.conv(x)

        # Retain the stride phase as well as context across odd-sized chunks.
        new_history = combined[:, x.shape[-1] * self.stride:, :]

        # [B, ceil(T / 2), 128]
        x = x.transpose(1, 2)

        x = self.norm(x)
        x = self.activation(x)

        # [B, ceil(T / 2), 384]
        x, new_hidden = self.gru(
            x,
            hidden
        )

        # [B, ceil(T / 2), 29]
        logits = self.classifier(x)

        return (
            logits,
            new_history,
            new_hidden
        )

    def forward(self, features):

        history, hidden = self.initial_state(
            features
        )

        logits, _, _ = self.step(
            features,
            history,
            hidden
        )

        return logits

    def output_lengths(self, input_lengths):

        # ceil(input_lengths / 2)
        return (
            input_lengths
            + self.stride
            - 1
        ) // self.stride

    def count_parameters(self):

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


if __name__ == "__main__":

    model = NimoASR()

    features = torch.randn(
        16,
        398,
        80
    )

    logits = model(features)

    parameters = model.count_parameters()

    print(model)

    print()
    print("Input:", features.shape)
    print("Output:", logits.shape)
    print(f"Parameters: {parameters:,}")
    print(
        f"FP32 weights: "
        f"{parameters * 4 / 1e6:.2f} MB"
    )
