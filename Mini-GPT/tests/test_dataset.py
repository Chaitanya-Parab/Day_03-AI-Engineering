import unittest
from pathlib import Path

import torch

from dataset import NextTokenDataset, create_dataloader
from tokenizer import WordTokenizer


class NextTokenDatasetTests(unittest.TestCase):
    def test_targets_are_shifted_forward_by_one_token(self) -> None:
        dataset = NextTokenDataset([5, 7, 9, 10, 13], context_length=3)

        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset[0][0].tolist(), [5, 7, 9])
        self.assertEqual(dataset[0][1].tolist(), [7, 9, 10])
        self.assertEqual(dataset[1][0].tolist(), [7, 9, 10])
        self.assertEqual(dataset[1][1].tolist(), [9, 10, 13])

    def test_dataloader_returns_batched_long_tensors(self) -> None:
        loader = create_dataloader(
            [5, 7, 9, 10, 13],
            context_length=3,
            batch_size=2,
            shuffle=False,
        )
        inputs, targets = next(iter(loader))

        self.assertEqual(inputs.shape, (2, 3))
        self.assertEqual(targets.shape, (2, 3))
        self.assertEqual(inputs.dtype, torch.long)
        self.assertEqual(targets.dtype, torch.long)
        self.assertTrue(torch.equal(inputs[:, 1:], targets[:, :-1]))

    def test_requires_enough_tokens_and_positive_sizes(self) -> None:
        with self.assertRaises(ValueError):
            NextTokenDataset([1, 2, 3], context_length=3)
        with self.assertRaises(ValueError):
            NextTokenDataset([1, 2, 3], context_length=0)
        with self.assertRaises(ValueError):
            create_dataloader([1, 2, 3, 4], context_length=2, batch_size=0)

    def test_real_training_corpus_produces_a_batch(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        tokenizer = WordTokenizer.from_file(project_dir / "data" / "training.txt")
        token_ids = tokenizer.encode(
            (project_dir / "data" / "training.txt").read_text(encoding="utf-8")
        )
        inputs, targets = next(
            iter(
                create_dataloader(
                    token_ids,
                    context_length=32,
                    batch_size=4,
                    shuffle=False,
                )
            )
        )

        self.assertEqual(inputs.shape, (4, 32))
        self.assertTrue(torch.equal(inputs[:, 1:], targets[:, :-1]))


if __name__ == "__main__":
    unittest.main()
