# SPDX-License-Identifier: Apache-2.0
"""Test accelerator identity without allocating a card or starting any game."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.run_paper_suite import cuda_inventory
from scripts.audit_paper_suite import hip_evidence


def backend(hip="6.0", count=1):
    props = SimpleNamespace(name="DCU", total_memory=2**34, gcnArchName="gfx906")
    return SimpleNamespace(version=SimpleNamespace(hip=hip),
                           cuda=SimpleNamespace(device_count=lambda: count,
                                                get_device_properties=lambda i: props))


class HipTests(unittest.TestCase):
    def test_nchw_layout_preserves_pixels_and_gradients(self):
        from clworldmodel.suites.hip import use_contiguous_convolutions
        for kind in (torch.nn.Conv2d, torch.nn.ConvTranspose2d):
            model = torch.nn.Sequential(kind(3, 4, 4, 2, 1)).double()
            x = torch.arange(2 * 8 * 8 * 3, dtype=torch.float64).view(2, 8, 8, 3)
            x = x.permute(0, 3, 1, 2).requires_grad_()
            self.assertFalse(x.is_contiguous())
            original = model(x)
            use_contiguous_convolutions(model)
            seen = []
            model[0].register_forward_pre_hook(lambda m, args: seen.append(args[0].is_contiguous()))
            actual = model(x)
            self.assertEqual(seen, [True])
            self.assertFalse(x.is_contiguous())
            torch.testing.assert_close(actual, original)
            inputs = (x, *model.parameters())
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs),
                                       torch.autograd.grad(original.sum(), inputs))

    def test_gru_forward_and_all_gradients_match_pytorch(self):
        from clworldmodel.suites.hip import UnfusedGRUCell
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(32)
            native = torch.nn.GRUCell(4, 3).double()
            before = torch.random.get_rng_state()
            cell = UnfusedGRUCell(native)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertEqual(list(cell.state_dict()), list(native.state_dict()))
            self.assertEqual(list(map(id, native.parameters())), list(map(id, cell.parameters())))
            x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
            h = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
            target, actual = native(x, h), cell(x, h)
            torch.testing.assert_close(actual, target, rtol=1e-12, atol=1e-12)
            inputs = (x, h, *native.parameters())
            ref = torch.autograd.grad(target.square().sum(), inputs)
            grad = torch.autograd.grad(actual.square().sum(), inputs)
            torch.testing.assert_close(grad, ref, rtol=1e-12, atol=1e-12)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                mixed = cell.float()(x.float(), h.float())
            self.assertEqual(mixed.dtype, torch.bfloat16)
            torch.testing.assert_close(mixed.float(), target.float(), rtol=.03, atol=.015)
            self.assertTrue(all(g.isfinite().all() for g in
                                torch.autograd.grad(mixed.float().sum(), inputs)))

    def test_hip_gru_scope(self):
        from clworldmodel.suites.hip import needs_unfused_gru
        def check_case(device="cuda", dtype="bfloat16", method="awm"):
            return needs_unfused_gru(SimpleNamespace(device=device, compute_dtype=dtype, method=method))
        with patch.object(torch.version, "hip", "5.7"):
            self.assertTrue(check_case())
            self.assertTrue(check_case(method="dv3"))
            self.assertFalse(check_case(method="pwm"))
            self.assertFalse(check_case(dtype="float32"))
            self.assertFalse(check_case(device="musa"))
        with patch.object(torch.version, "hip", None):
            self.assertFalse(check_case())

    @patch("scripts.run_paper_suite.subprocess.check_output", side_effect=AssertionError)
    def test_hip_evidence(self, unused):
        env = {"HIP_VISIBLE_DEVICES": "2", "SLURM_JOB_ID": "35",
               "ROCM_PATH": "/public/software/compiler/dtk-24.04.1"}
        with patch("scripts.run_paper_suite.hip_driver_version", return_value=60000000):
            cards, visible, extra = cuda_inventory(backend(), env)
        self.assertEqual((cards, visible), (["DCU"], "2"))
        self.assertEqual(extra["gpu_memory_bytes"], 2**34)
        self.assertEqual(extra["slurm_job_id"], "35")
        self.assertEqual(extra["hip_arch"], "gfx906")
        self.assertEqual(extra["dtk"], "dtk-24.04.1")
        meta = dict(extra, gpu=cards, gpu_count=1)
        result = hip_evidence(meta, {"peak_cuda_bytes": 4096})
        self.assertEqual(result["device"], "hip")
        self.assertEqual(result["peak_hip_bytes"], 4096)
        for key in ("hip", "gpu", "gpu_count", "gpu_memory_bytes", "hip_driver"):
            with self.assertRaises(ValueError):
                hip_evidence(dict(meta, **{key: None}), {"peak_cuda_bytes": 4096})
        with self.assertRaises(ValueError):
            hip_evidence(meta, {})

    def test_reject_nonisolated_hip(self):
        for count in (0, 2):
            with self.assertRaisesRegex(RuntimeError, "one visible"):
                cuda_inventory(backend(count=count), {})

    def test_nvidia_path_unchanged(self):
        with patch("scripts.run_paper_suite.subprocess.check_output",
                   return_value="NVIDIA, uuid, version\n") as query:
            self.assertEqual(cuda_inventory(backend(hip=None), {"CUDA_VISIBLE_DEVICES": "1"}),
                             (["NVIDIA, uuid, version"], "1", {}))
        self.assertEqual(query.call_args.args[0][0], "nvidia-smi")
