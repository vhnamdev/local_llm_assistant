
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader


class LanguageModelDataset(Dataset):

    def __init__(
        self,
        tokens: torch.Tensor,
        context_length: int,
        stride: int = 1
    ):

        if tokens.ndim != 1:
            raise ValueError("Tokens must be a 1D tensor")

        if tokens.dtype != torch.long:
            raise ValueError("Tokens must have dtype torch.long")

        if context_length <= 0:
            raise ValueError("Context length must be positive")

        if stride <= 0:
            raise ValueError("Stride must be positive")

        if len(tokens) <= context_length:
            raise ValueError("Not enough tokens")

        self.tokens = tokens

        self.context_length = context_length

        self.stride = stride


    def __len__(self) -> int:

        return (
            (len(self.tokens) - self.context_length - 1)
            // self.stride
        ) + 1


    def __getitem__(
        self,
        index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        start = index * self.stride

        end = start + self.context_length

        x = self.tokens[start:end]

        y = self.tokens[start + 1:end + 1]

        return x, y
def create_dataloader(
    path: Path,
    batch_size: int,
    context_length: int,
    stride: int = 1,
    shuffle: bool = True,
    drop_last: bool = False
) -> DataLoader:

    tokens = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    dataset = LanguageModelDataset(
        tokens=tokens,
        context_length=context_length,
        stride=stride
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0
    )

    return dataloader


if __name__ == "__main__":

    # Unit test with synthetic data

    toy_tokens = torch.arange(
        10,
        dtype=torch.long
    )

    toy_dataset = LanguageModelDataset(
        tokens=toy_tokens,
        context_length=4,
        stride=1
    )

    assert len(toy_dataset) == 6

    x, y = toy_dataset[0]

    assert x.tolist() == [0, 1, 2, 3]

    assert y.tolist() == [1, 2, 3, 4]

    x, y = toy_dataset[5]

    assert x.tolist() == [5, 6, 7, 8]

    assert y.tolist() == [6, 7, 8, 9]

    print("Dataset unit tests passed.")

    # Real dataset test

    base_dir = Path(__file__).resolve().parent

    train_path = base_dir / "tokenized" / "train.pt"

    batch_size = 16

    context_length = 256

    train_loader = create_dataloader(
        path=train_path,
        batch_size=batch_size,
        context_length=context_length,
        stride=1,
        shuffle=True,
        drop_last=True
    )

    x, y = next(iter(train_loader))

    assert x.shape == (batch_size, context_length)

    assert y.shape == (batch_size, context_length)

    assert torch.equal(
        x[:, 1:],
        y[:, :-1]
    )

    print("\nDataset samples:", len(train_loader.dataset))

    print("Number of batches:", len(train_loader))

    print("Input shape:", x.shape)

    print("Target shape:", y.shape)

    print("Input dtype:", x.dtype)

    print("Target dtype:", y.dtype)

    print("\nInput sample:")

    print(x[0, :20])

    print("\nTarget sample:")

    print(y[0, :20])

    print("\nAll tests passed.")
