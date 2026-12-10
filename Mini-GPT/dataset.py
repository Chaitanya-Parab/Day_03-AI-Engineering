"""Create shifted next-token examples and batches for Mini GPT."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset


class NextTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Return fixed-length inputs and targets shifted by one token."""

    def __init__(self, token_ids: Sequence[int], context_length: int) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be greater than zero.")
        if len(token_ids) <= context_length:
            raise ValueError(
                "Need at least context_length + 1 tokens to create an example."
            )

        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.context_length = context_length

    def __len__(self) -> int:
        """Return the number of complete sliding windows in the token stream."""
        return len(self.token_ids) - self.context_length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return an input window and the matching one-token-shifted target."""
        if index < 0 or index >= len(self):
            raise IndexError("Dataset index is outside the available windows.")

        input_ids = self.token_ids[index : index + self.context_length]
        target_ids = self.token_ids[
            index + 1 : index + self.context_length + 1
        ]
        return input_ids, target_ids


def create_dataloader(
    token_ids: Sequence[int],
    context_length: int,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    """Build batches of shifted input/target pairs for model training."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    dataset = NextTokenDataset(token_ids, context_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
