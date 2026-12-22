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

    def test_margin_keeps_double_precision_without_device_sort(self):
        import torch
        from clworldmodel.routing import TwoFrameReconstructionRouter

        devices = ["cpu"]
        if hasattr(torch, "musa") and torch.musa.is_available():
            devices.append("musa")
        for device in devices:
            router = TwoFrameReconstructionRouter((1, 2, 3))
            x = torch.zeros(1, 1, 1, 1, device=device)
            with patch.object(torch.Tensor, "sort", side_effect=AssertionError("No FP64 sort kernel")):
                for reset, values in [(True, (1., 1., 2.)), (False, (2.**-14, 0., 2.))]:
                    ids = router.route(x, torch.tensor([reset], device=device),
                                       lambda k, obs, rows, first: obs + values[k - 1])
            self.assertEqual(ids.device, x.device)
            self.assertEqual(ids.item(), 2)
            self.assertEqual(router.events[0]["selected_route_id"], 1)
            self.assertEqual(router.events[1]["margin"], 2.**-29)


class SmokeEvidenceTests(unittest.TestCase):
    def test_musa_evidence_requires_allocator_and_corresponding_physical_card(self):
        from scripts.audit_paper_suite import musa_evidence
        meta = {"musa": "50200", "torch_musa": "2.11.0", "visible_devices": "5",
                "gpu_count": 1, "gpu": ["5, MTT S4000, example, 5.2.0-server"]}
        mem = {"peak_musa_bytes": 512, "peak_cuda_bytes": 0}
        self.assertEqual(musa_evidence(meta, mem)["peak_musa_bytes"], 512)
        for change in ({"visible_devices": "0"}, {"gpu_count": 2}, {"gpu": []}, {"musa": None}):
            with self.assertRaises(ValueError):
                musa_evidence(dict(meta, **change), mem)
        with self.assertRaises(ValueError):
            musa_evidence(meta, {"peak_cuda_bytes": 512})
