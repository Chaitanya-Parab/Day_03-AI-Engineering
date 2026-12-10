"""Train MiniGPT from the project's text corpus and save a checkpoint."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from dataset import create_dataloader
from device_utils import resolve_device
from model import GPTConfig, MiniGPT
from tokenizer import WordTokenizer


def train_model(
    data_path: str | Path = Path("data/training.txt"),
    checkpoint_path: str | Path = Path("model/mini_gpt.pt"),
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    context_length: int = 32,
    device: str | torch.device | None = None,
    seed: int = 42,
) -> tuple[MiniGPT, list[float]]:
    """Train a randomly initialized MiniGPT and save its training checkpoint."""
    if epochs <= 0:
        raise ValueError("epochs must be greater than zero.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite number greater than zero.")

    torch.manual_seed(seed)
    selected_device = resolve_device(device)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    training_text = Path(data_path).read_text(encoding="utf-8")
    tokenizer = WordTokenizer.from_text(training_text)
    token_ids = tokenizer.encode(training_text)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=context_length,
    )
    train_loader = create_dataloader(
        token_ids,
        context_length=context_length,
        batch_size=batch_size,
    )

    model = MiniGPT(config).to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    epoch_losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(selected_device)
            targets = targets.to(selected_device)

            logits = model(inputs)
            loss = loss_function(
                logits.reshape(-1, config.vocab_size),
                targets.reshape(-1),
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            token_count = targets.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

        epoch_loss = total_loss / total_tokens
        epoch_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1:03d}/{epochs} | loss: {epoch_loss:.4f}")

    checkpoint_file = Path(checkpoint_path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": {
                "vocab_size": config.vocab_size,
                "embedding_dim": config.embedding_dim,
                "num_heads": config.num_heads,
                "num_layers": config.num_layers,
                "context_length": config.context_length,
                "dropout": config.dropout,
            },
            "vocabulary": list(tokenizer.vocabulary),
            "epoch": epochs,
            "loss": epoch_losses[-1],
            "seed": seed,
        },
        checkpoint_file,
    )
    print(f"Saved checkpoint to {checkpoint_file}")
    return model, epoch_losses


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Mini GPT language model.")
    parser.add_argument("--data-path", default="data/training.txt")
    parser.add_argument("--checkpoint-path", default="model/mini_gpt.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(arguments)


def main() -> None:
    args = _parse_args()
    device = None if args.device == "auto" else args.device
    train_model(
        data_path=args.data_path,
        checkpoint_path=args.checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        context_length=args.context_length,
        device=device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
