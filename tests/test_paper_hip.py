# SPDX-License-Identifier: Apache-2.0
"""Test accelerator identity without allocating a card or starting any game."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.run_paper_suite import cuda_inventory
from scripts.audit_paper_suite import hip_evidence


def backend(hip="6.0", count=1):
    props = SimpleNamespace(name="DCU", total_memory=2**34, gcnArchName="gfx906")
    return SimpleNamespace(version=SimpleNamespace(hip=hip),
                           cuda=SimpleNamespace(device_count=lambda: count,
                                                get_device_properties=lambda i: props))


class HipTests(unittest.TestCase):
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
