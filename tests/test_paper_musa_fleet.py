# SPDX-License-Identifier: Apache-2.0
"""The source and destination must never own the same pending run."""
import unittest

from scripts import paper_musa_fleet as m
from scripts.paper_fleet import initial_plan


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.jobs = initial_plan("3080")
        self.states = {job.name: "pending" for job in self.jobs}
        self.states[self.jobs[0].name] = "running"
        self.receipt = dict(host="3080", paused=True, states=self.states)

    def test_first_and_second_wave_are_distinct(self):
        slots = m.allocate(self.receipt)
        self.assertEqual(len(slots), 19)
        self.assertEqual({s["unit"] for s in slots}, set(self.states) - {"s0-atari-dv3"})
        for wave in (0, 1):
            batch = [s for s in slots if s["wave"] == wave]
            self.assertEqual({s["gpu"] for s in batch}, set(range(8)))
            self.assertEqual(len(batch), 8)
            self.assertTrue(all(s["lane"] == wave for s in batch))
        for s in slots:
            src = next(j for j in self.jobs if j.name == s["unit"])
            self.assertEqual(s["seed"], src.seed)
            self.assertEqual(s["source_host"], "3080")
            self.assertEqual(s["commit"], m.PIN)

    def test_reject_live_queue_and_stale_assignment(self):
        for receipt in [dict(self.receipt, paused=False), dict(self.receipt, host="3090"),
                        dict(self.receipt, states={}),
                        dict(self.receipt, states={**self.states, "s2-atari-arrow": "running"})]:
            with self.assertRaises(ValueError):
                m.allocate(receipt)

    def test_retry_preserves_original_cell_and_requires_failed_predecessor(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        old = dict(unit="s0-atari-er", suite="atari", method="er", seed=123456789,
                   gpu=1, lane=0, compute_dtype="bfloat16", slot=0, profile="pilot",
                   commit="a" * 40)
        new = dict(old, lane=2, wm_grad_guard=True, commit="b" * 40, branch=m.GUARD_BRANCH)
        with TemporaryDirectory() as td:
            root = Path(td)
            d = root / "attempts" / old["unit"] / "attempt1"
            d.mkdir(parents=True)
            (d / "exit").write_text("1")
            (d / "placement.json").write_text(json.dumps(old))
            (root / "plan.json").write_text(json.dumps([new]))
            self.assertEqual(m.guarded_job(root, old["unit"]), new)
            for change in (dict(seed=0), dict(method="ewc"), dict(branch="wrong"),
                           dict(lane=-1), dict(wm_grad_guard=False)):
                (root / "plan.json").write_text(json.dumps([dict(new, **change)]))
                with self.assertRaises(ValueError):
                    m.guarded_job(root, old["unit"])
            (root / "plan.json").write_text(json.dumps([new]))
            (d / "exit").write_text("0")
            with self.assertRaises(ValueError):
                m.guarded_job(root, old["unit"])

    def test_relay_must_be_fresh_and_pinned(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "upstream.bundle"
            path.write_bytes(b"fixture")
            with patch.object(m.subprocess, "check_output", return_value="b" * 40 + " refs/heads/" + m.BRANCH):
                with self.assertRaisesRegex(ValueError, "commit"):
                    m.relay_source(path)
            with patch.object(m.time, "time", return_value=path.stat().st_mtime + 650):
                with self.assertRaisesRegex(ValueError, "fresh"):
                    m.relay_source(path)
            with patch.object(m.subprocess, "check_output", return_value=m.PIN + " refs/heads/" + m.BRANCH):
                self.assertEqual(m.relay_source(path), str(path.resolve()))

    def test_tail_waits_for_same_card_success(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        jobs = m.allocate(self.receipt)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                m.wait_for_prior(root, jobs, jobs[0])
            folder = root / "jobs" / jobs[0]["unit"]
            folder.mkdir(parents=True)
            with self.assertRaises(RuntimeError):
                m.wait_for_prior(root, jobs, jobs[16])
            (folder / "exit").write_text("1")
            with self.assertRaises(RuntimeError):
                m.wait_for_prior(root, jobs, jobs[16])
            (folder / "exit").write_text("0")
            with patch.object(m, "check_result") as verify:
                m.wait_for_prior(root, jobs, jobs[16])
                verify.assert_called_once_with(jobs[0], folder / "pilot", "pilot")
