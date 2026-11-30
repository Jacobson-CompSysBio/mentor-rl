"""The real-weight loader can use a smaller DP allocation than production."""
from copy import deepcopy
from pathlib import Path
import unittest

from scripts.qualify_comparison_weight_load import weight_load_config
from scripts.world_model_s0_zero3 import deepspeed_config, load_matrix, select_arm


class WeightLoadConfigTests(unittest.TestCase):
    def test_diagnostic_does_not_relax_or_mutate_the_production_batch(self):
        matrix, _ = load_matrix(Path(__file__).resolve().parents[1] / "config/world_model_s0_model_comparison.json")
        original = deepcopy(matrix)
        for method in ("inkling-s0-lora-r32", "inkling-s0-full"):
            arm = select_arm(matrix, method)
            with self.assertRaisesRegex(ValueError, "divide"):
                deepspeed_config(matrix, arm, 16)
            diagnostic = weight_load_config(matrix, arm, 16)
            production = deepspeed_config(matrix, arm, 184)
            self.assertEqual(diagnostic["train_batch_size"], 16)
            self.assertEqual(diagnostic["gradient_accumulation_steps"], 1)
            self.assertEqual(diagnostic["zero_optimization"], production["zero_optimization"])
            self.assertEqual(diagnostic["optimizer"], production["optimizer"])
        self.assertEqual(matrix, original)


if __name__ == "__main__":
    unittest.main()
