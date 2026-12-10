import tempfile
import unittest
from pathlib import Path

import torch

from model import GPTConfig, MiniGPT
from train import train_model


class TrainingTests(unittest.TestCase):
    def test_training_reduces_loss_and_saves_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_path = directory / "training.txt"
            checkpoint_path = directory / "mini_gpt.pt"
            data_path.write_text(
                "the baker smiles . the child visits the shop . " * 12,
                encoding="utf-8",
            )

            _, losses = train_model(
                data_path=data_path,
                checkpoint_path=checkpoint_path,
                epochs=6,
                batch_size=16,
                learning_rate=1e-2,
                context_length=8,
                device="cpu",
                seed=42,
            )

            self.assertLess(losses[-1], losses[0])
            self.assertTrue(checkpoint_path.exists())

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(checkpoint["epoch"], 6)
            self.assertEqual(checkpoint["config"]["context_length"], 8)
            self.assertEqual(checkpoint["vocabulary"][:2], ["<unk>", "<eos>"])
            self.assertIn("model_state_dict", checkpoint)
            self.assertIn("optimizer_state_dict", checkpoint)

            restored_model = MiniGPT(GPTConfig(**checkpoint["config"]))
            restored_model.load_state_dict(checkpoint["model_state_dict"])
            logits = restored_model(torch.tensor([[2, 3]], dtype=torch.long))
            self.assertEqual(
                logits.shape,
                (1, 2, checkpoint["config"]["vocab_size"]),
            )


if __name__ == "__main__":
    unittest.main()
