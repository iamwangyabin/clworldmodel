# SPDX-License-Identifier: Apache-2.0
"""Check the precision change using fixed tensors, without running a game."""
import unittest
from unittest.mock import patch

import torch

from clworldmodel.precision import autocast_context
from clworldmodel.suites.spec import COURSES, METHODS, Experiment


class PrecisionTests(unittest.TestCase):
    def test_budgets_and_legacy_config(self):
        for suite in COURSES:
            for method in METHODS:
                for device in ("cuda", "musa"):
                    args = (suite, method, "pilot", 42, device)
                    old = Experiment(*args).resolved()
                    new = Experiment(*args, compute_dtype="bfloat16").resolved()
                    self.assertNotIn("compute_dtype", old)
                    self.assertEqual(old["protocol"], f"PaperSuite-v3-{suite}-pilot")
                    self.assertEqual(new.pop("compute_dtype"), "bfloat16")
                    self.assertEqual(new.pop("precision")["parameters"], "float32")
                    self.assertEqual(new["protocol"], f"PaperSuite-v3-bf16-{suite}-pilot")
                    new["protocol"] = old["protocol"]
                    if method == "awm":
                        self.assertEqual(new["options"]["compute_dtype"], "bfloat16")
                        new["options"]["compute_dtype"] = "float32"
                    self.assertEqual(old, new)

    def test_no_silent_fallback(self):
        for device, dtype in (("cpu", "bfloat16"), ("musa", "float16")):
            with self.assertRaises(ValueError):
                Experiment("atari", "er", "smoke", 123, device, compute_dtype=dtype)
        with patch("torch.device") as device, patch("torch.autocast") as amp:
            device.return_value.type = "musa"
            with autocast_context("musa", "bfloat16"):
                pass
            self.assertEqual(amp.call_args.kwargs["device_type"], "musa")
            self.assertEqual(amp.call_args.kwargs["dtype"], torch.bfloat16)

    def test_check_real_outputs_and_remove_hooks(self):
        from clworldmodel.suites.runtime import verify_precision
        layer = torch.nn.Linear(4, 4)
        x = torch.ones(2, 4)
        with self.assertRaises(RuntimeError):
            with verify_precision({"world": layer}):
                layer(x)
        self.assertFalse(layer._forward_hooks)
        with verify_precision({"world": layer}) as evidence:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                layer(x)
        self.assertEqual(evidence["world"]["output"], "torch.bfloat16")
        self.assertEqual(evidence["world"]["weight"], "torch.float32")
        self.assertFalse(layer._forward_hooks)
