"""Offline export check. Requires the training packages, no GPU or network."""

import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from .export_base import export
from .model import Generator


class ExportTests(unittest.TestCase):
    def test_reconstructed_base_preserves_embedding_and_quantizes_projection(self):
        torch.manual_seed(9)
        with tempfile.TemporaryDirectory() as root:
            source, target = Path(root) / "tiny", Path(root) / "export"
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=32,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    tie_word_embeddings=True,
                )
            ).half()
            model.save_pretrained(source)
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel({"<end>": 0, "score": 1})),
                eos_token="<end>",
            )
            tokenizer.save_pretrained(source)
            export(str(source), target, cpu=True)
            reloaded = AutoModelForCausalLM.from_pretrained(target, dtype=torch.float16)
            self.assertFalse(hasattr(reloaded.config, "quantization_config"))
            self.assertEqual(AutoTokenizer.from_pretrained(target).encode("score"), [1])
            self.assertTrue(
                torch.equal(model.model.embed_tokens.weight, reloaded.model.embed_tokens.weight)
            )
            before = model.model.layers[0].self_attn.q_proj.weight
            after = reloaded.model.layers[0].self_attn.q_proj.weight
            self.assertFalse(torch.equal(before, after))
            self.assertLess(float((before - after).detach().norm() / before.detach().norm()), 0.2)
            with self.assertRaises(FileExistsError):
                export(str(source), target, cpu=True)
            generator = Generator(str(target), None, cpu=True, cpu_bf16=True)
            self.assertEqual(generator.model.dtype, torch.bfloat16)
            self.assertEqual(generator.model.device.type, "cpu")
            self.assertTrue(
                torch.equal(
                    generator.model.model.layers[0].self_attn.q_proj.weight, after.bfloat16()
                )
            )


if __name__ == "__main__":
    unittest.main()
