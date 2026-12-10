"""Load a trained MiniGPT checkpoint and generate text from a prompt."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import torch

from device_utils import resolve_device
from model import GPTConfig, MiniGPT
from tokenizer import WordTokenizer


def load_checkpoint(
    checkpoint_path: str | Path = Path("model/mini_gpt.pt"),
    device: str | torch.device | None = None,
) -> tuple[MiniGPT, WordTokenizer]:
    """Restore the model and vocabulary saved by train.py."""
    selected_device = resolve_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=selected_device,
        weights_only=True,
    )
    required_fields = {"model_state_dict", "config", "vocabulary"}
    if not isinstance(checkpoint, dict) or not required_fields.issubset(checkpoint):
        raise ValueError("Checkpoint is missing model configuration or vocabulary.")

    config = GPTConfig(**checkpoint["config"])
    tokenizer = WordTokenizer(checkpoint["vocabulary"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint vocabulary size does not match model config.")

    model = MiniGPT(config).to(selected_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def generate_text(
    model: MiniGPT,
    tokenizer: WordTokenizer,
    starting_text: str,
    num_words: int = 20,
    temperature: float = 1.0,
) -> str:
    """Generate up to num_words new word tokens, stopping early at <eos>."""
    if num_words < 0:
        raise ValueError("num_words cannot be negative.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite number greater than zero.")

    token_ids = tokenizer.encode(starting_text, add_eos=False)
    if not token_ids:
        raise ValueError("Starting text must contain at least one word.")

    if num_words == 0:
        return tokenizer.decode(token_ids)

    model.eval()
    model_device = next(model.parameters()).device
    generated_word_count = 0
    reached_eos = False
    max_token_steps = max(num_words * 4, num_words + model.config.context_length)

    with torch.inference_mode():
        for _ in range(max_token_steps):
            if generated_word_count >= num_words:
                break

            context_ids = token_ids[-model.config.context_length :]
            input_ids = torch.tensor(
                [context_ids],
                dtype=torch.long,
                device=model_device,
            )
            probabilities = model.next_token_probabilities(
                input_ids,
                temperature=temperature,
            )
            next_token_id = torch.multinomial(probabilities, num_samples=1).item()

            if next_token_id == tokenizer.eos_id:
                reached_eos = True
                break

            token_ids.append(next_token_id)
            next_token = tokenizer.vocabulary[next_token_id]
            if any(character.isalnum() or character == "_" for character in next_token):
                generated_word_count += 1

    if not reached_eos and generated_word_count < num_words:
        raise RuntimeError(
            "Could not generate the requested number of words within the token limit."
        )
    return tokenizer.decode(token_ids)


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with Mini GPT.")
    parser.add_argument("--prompt", help="Starting sentence; prompts interactively if omitted.")
    parser.add_argument("--num-words", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--checkpoint", default="model/mini_gpt.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(arguments)


def main() -> None:
    args = _parse_args()
    starting_text = args.prompt
    if starting_text is None:
        starting_text = input("Starting sentence: ")

    model, tokenizer = load_checkpoint(args.checkpoint, device=args.device)
    print(
        generate_text(
            model,
            tokenizer,
            starting_text,
            num_words=args.num_words,
            temperature=args.temperature,
        )
    )


if __name__ == "__main__":
    main()
