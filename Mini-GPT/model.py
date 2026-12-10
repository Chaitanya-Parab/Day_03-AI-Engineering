"""A small decoder-only Transformer built with PyTorch layers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters that define the Mini GPT architecture."""

    vocab_size: int
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    context_length: int = 32
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be greater than zero.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than zero.")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be greater than zero.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be greater than zero.")
        if self.context_length <= 0:
            raise ValueError("context_length must be greater than zero.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0).")


class CausalSelfAttention(nn.Module):
    """Attend to current and earlier positions, never to future positions."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.context_length = config.context_length
        self.head_dim = config.embedding_dim // config.num_heads

        self.qkv_projection = nn.Linear(
            config.embedding_dim, 3 * config.embedding_dim
        )
        self.output_projection = nn.Linear(
            config.embedding_dim, config.embedding_dim
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        )
        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, config.context_length, config.context_length),
            persistent=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError("Attention input must have shape [batch, time, channels].")

        batch_size, sequence_length, _ = inputs.shape
        if sequence_length > self.context_length:
            raise ValueError("Input sequence exceeds the configured context length.")

        qkv = self.qkv_projection(inputs)
        qkv = qkv.view(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        visible_positions = self.causal_mask[
            :, :, :sequence_length, :sequence_length
        ]
        scores = scores.masked_fill(
            ~visible_positions, torch.finfo(scores.dtype).min
        )
        weights = F.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        attended = weights @ value
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, -1
        )
        return self.output_dropout(self.output_projection(attended))


class FeedForward(nn.Module):
    """Apply a two-layer MLP independently at each sequence position."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.embedding_dim
        self.layers = nn.Sequential(
            nn.Linear(config.embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TransformerBlock(nn.Module):
    """Combine causal attention and a feed-forward layer with residuals."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.feed_forward_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feed_forward = FeedForward(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs + self.attention(self.attention_norm(inputs))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class MiniGPT(nn.Module):
    """Map token sequences to next-token logits and probabilities."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(
            config.context_length, config.embedding_dim
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.language_model_head = nn.Linear(
            config.embedding_dim, config.vocab_size, bias=False
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return raw next-token logits with shape [batch, time, vocabulary]."""
        if token_ids.ndim != 2:
            raise ValueError("Model input must have shape [batch, time].")

        sequence_length = token_ids.size(1)
        if sequence_length == 0:
            raise ValueError("Model input must contain at least one token.")
        if sequence_length > self.config.context_length:
            raise ValueError("Input sequence exceeds the configured context length.")

        positions = torch.arange(sequence_length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)

        for block in self.blocks:
            hidden = block(hidden)

        hidden = self.final_norm(hidden)
        return self.language_model_head(hidden)

    def next_token_probabilities(
        self, token_ids: torch.Tensor, temperature: float = 1.0
    ) -> torch.Tensor:
        """Return next-token probabilities for the final input position."""
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be a finite number greater than zero.")

        final_position_logits = self(token_ids)[:, -1, :] / temperature
        return torch.softmax(final_position_logits, dim=-1)
