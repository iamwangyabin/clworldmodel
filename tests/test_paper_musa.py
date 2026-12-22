# SPDX-License-Identifier: Apache-2.0
"""The MUSA binding must preserve the NVIDIA protocol and evaluation isolation."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from clworldmodel.suites.spec import COURSES, METHODS, Experiment


class MusaTests(unittest.TestCase):
    def test_only_the_device_changes(self):
        for course in COURSES:
            for method in METHODS:
                cfg = Experiment(course, method, "pilot", 42, "cuda").resolved()
                self.assertEqual(Experiment(course, method, "pilot", 42, "musa").resolved(),
                                 dict(cfg, device="musa"))
        with self.assertRaises(ValueError):
            Experiment("atari", "dv3", "pilot", 42, "musa:1")

    def test_frozen_forks_visible_musa_generator(self):
        from clworldmodel.suites.runtime import frozen
        agent = SimpleNamespace(modules=dict, spec=SimpleNamespace(device="musa"))
        with patch("torch.random.fork_rng") as fork:
            with frozen(agent):
                fork.assert_called_once_with(devices=[0], device_type="musa")
