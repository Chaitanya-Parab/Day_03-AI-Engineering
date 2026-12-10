"""A simple word-level tokenizer and vocabulary for the Mini GPT project."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

UNK_TOKEN = "<unk>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = (UNK_TOKEN, EOS_TOKEN)

_TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
_PUNCTUATION_SPACING = re.compile(r"\s+([,.;!?])")


def clean_text(text: str) -> str:
    """Lowercase text and collapse runs of whitespace to single spaces."""
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    """Split normalized text into word and punctuation tokens."""
    return _TOKEN_PATTERN.findall(clean_text(text))


class WordTokenizer:
    """Maps words to IDs and IDs back to readable text."""

    def __init__(self, vocabulary: Sequence[str]) -> None:
        if tuple(vocabulary[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("Vocabulary must start with <unk> and <eos>.")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary tokens must be unique.")

        self.vocabulary = tuple(vocabulary)
        self.token_to_id = {
            token: token_id for token_id, token in enumerate(self.vocabulary)
        }

    @classmethod
    def from_text(cls, text: str) -> WordTokenizer:
        """Build a stable vocabulary from the tokens found in text."""
        words = set(tokenize(text))
        vocabulary = [*SPECIAL_TOKENS, *sorted(words.difference(SPECIAL_TOKENS))]
        return cls(vocabulary)

    @classmethod
    def from_file(cls, path: str | Path) -> WordTokenizer:
        """Read UTF-8 training text from a file and build its vocabulary."""
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_text(text)

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return len(self.vocabulary)

    @property
    def unk_id(self) -> int:
        """Return the ID used when a word is not in the vocabulary."""
        return self.token_to_id[UNK_TOKEN]

    @property
    def eos_id(self) -> int:
        """Return the ID that marks the end of a text sequence."""
        return self.token_to_id[EOS_TOKEN]

    def encode(self, text: str, add_eos: bool = True) -> list[int]:
        """Convert text to IDs, using <unk> for unseen tokens."""
        words = tokenize(text)
        if not words:
            return []

        token_ids = [self.token_to_id.get(word, self.unk_id) for word in words]
        if add_eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(
        self, token_ids: Iterable[int], skip_eos: bool = True
    ) -> str:
        """Convert IDs back to text, preserving <unk> for unknown words."""
        words = []
        for token_id in token_ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Token ID {token_id} is outside the vocabulary.")

            word = self.vocabulary[token_id]
            if skip_eos and word == EOS_TOKEN:
                continue
            words.append(word)

        text = " ".join(words)
        return _PUNCTUATION_SPACING.sub(r"\1", text)
