import unittest
from pathlib import Path

from tokenizer import WordTokenizer, clean_text, tokenize


class WordTokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = WordTokenizer.from_text("Hello, blue sky!")

    def test_cleaning_and_punctuation_tokenization(self) -> None:
        self.assertEqual(clean_text("  Hello   WORLD! "), "hello world!")
        self.assertEqual(
            tokenize("Hello, blue sky!"),
            ["hello", ",", "blue", "sky", "!"],
        )

    def test_reserved_tokens_start_the_vocabulary(self) -> None:
        self.assertEqual(self.tokenizer.vocabulary[:2], ("<unk>", "<eos>"))

    def test_encode_adds_eos_and_decode_restores_text(self) -> None:
        token_ids = self.tokenizer.encode("Hello, blue sky!")

        self.assertEqual(token_ids[-1], self.tokenizer.eos_id)
        self.assertEqual(self.tokenizer.decode(token_ids), "hello, blue sky!")

    def test_unknown_word_maps_to_unk(self) -> None:
        self.assertEqual(
            self.tokenizer.encode("moon"),
            [self.tokenizer.unk_id, self.tokenizer.eos_id],
        )
        self.assertEqual(
            self.tokenizer.decode([self.tokenizer.unk_id]),
            "<unk>",
        )

    def test_empty_text_has_no_tokens_or_eos(self) -> None:
        self.assertEqual(self.tokenizer.encode("   "), [])
        self.assertEqual(self.tokenizer.decode([]), "")

    def test_vocabulary_can_be_built_from_training_file(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        tokenizer = WordTokenizer.from_file(project_dir / "data" / "training.txt")

        self.assertGreater(tokenizer.vocab_size, len(("<unk>", "<eos>")))
        self.assertIn("baker", tokenizer.token_to_id)


if __name__ == "__main__":
    unittest.main()
