# SPDX-License-Identifier: Apache-2.0
"""Check the research matrix and restart logic without running an environment."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from clworldmodel.suites.spec import COURSES, METHODS, Experiment
from scripts import paper_fleet as fleet


class TestFleet(unittest.TestCase):
    def test_scnet_reservation_does_not_block_other_seeds_or_claim_a_result(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            jobs = fleet.plan("3090")
            job, sibling = [j for j in jobs if j.method == "dv3"][:2]
            (root / "jobs").mkdir()
            with self.assertRaises(ValueError):
                fleet.reserve_scnet(root, jobs[0])
            receipt = fleet.reserve_scnet(root, job)
            self.assertEqual(receipt["source"], job.record())
            self.assertEqual(fleet.inspect(root, job), "transferred")
            self.assertEqual(fleet.choose([job, sibling], fleet.snapshot(root, jobs)["states"]), sibling)
            with self.assertRaises(FileExistsError):
                fleet.reserve_scnet(root, job)
            (root / "jobs" / sibling.name).mkdir()
            with self.assertRaises(FileExistsError):
                fleet.reserve_scnet(root, sibling)
            dest = root / "jobs" / job.name / "scnet-transfer.json"
            wrong = dict(receipt, source=sibling.record())
            dest.write_text(json.dumps(wrong))
            self.assertEqual(fleet.inspect(root, job), "invalid")
            dest.write_text(json.dumps(receipt))
            (dest.parent / "pilot").mkdir()
            self.assertEqual(fleet.inspect(root, job), "invalid")

    def test_initial_plan_is_a_partition(self):
        jobs = [job for host in fleet.LANES for job in fleet.initial_plan(host)]
        self.assertEqual(len(jobs), 120)
        self.assertEqual({(j.suite, j.method, j.seed) for j in jobs},
                         set(itertools.product(COURSES, METHODS, [123456789, 1337, 31337, 42, 987654321])))
        self.assertEqual(len({j.name for j in jobs}), 120)
        for host in fleet.LANES:
            lane = fleet.initial_plan(host)
            self.assertEqual([j.slot for j in lane], sorted(j.slot for j in lane))
            for j in lane:
                self.assertTrue(host == "3090" or j.suite != "coom")
                self.assertTrue(host != "3080" or j.suite == "atari")
                self.assertEqual(Experiment(j.suite, j.method, "pilot", j.seed).resolved()["classification"], "pilot")
        self.assertEqual([fleet.initial_plan(h)[0].name for h in fleet.LANES],
                         ["s0-coinrun-awm", "s0-atari-packnet", "s0-coom-arrow", "s0-atari-dv3"])

    def test_restart_and_failure(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            lane = fleet.plan("3090")
            first = lane[0]
            self.assertEqual(fleet.inspect(root, first), "pending")
            folder = root / "jobs" / first.name
            folder.mkdir(parents=True)
            self.assertEqual(fleet.inspect(root, first), "interrupted")
            (folder / "exit").write_text("1\n")
            self.assertEqual(fleet.inspect(root, first), "failed")
            (folder / "exit").write_text("0\n")
            self.assertEqual(fleet.inspect(root, first), "invalid")
            statuses = {j.name: fleet.inspect(root, j) for j in lane}
            self.assertEqual(fleet.choose(lane, statuses), lane[1])
            statuses[lane[-1].name] = "running"
            self.assertIsNone(fleet.choose(lane, statuses))
            statuses = {j.name: "done" for j in lane}
            statuses[first.name] = "failed"
            statuses[lane[8].name] = "pending"
            self.assertIsNone(fleet.choose(lane, statuses))

    def test_budget_and_identity(self):
        job = fleet.plan("3090")[0]
        cfg = json.loads(json.dumps(Experiment(job.suite, job.method, "pilot", job.seed).resolved()))
        manifest = {"git": {"commit": fleet.LEGACY_PIN, "dirty": False, "upstream": "origin/" + fleet.LEGACY_BRANCH,
                             "ahead": 0, "behind": 0}, "config": cfg}
        counts = dict(agent_decisions=1600000, collected_transitions=1600000, wm_online_updates=97600,
                      actor_updates=78200, critic_updates=78200, eval_episodes=576)
        summary = {"complete": True, "classification": "pilot", "counts": counts}
        self.assertTrue(fleet.valid(job, manifest, summary))
        counts["eval_episodes"] -= 1
        self.assertFalse(fleet.valid(job, manifest, summary))
        counts["eval_episodes"] += 1
        cfg["seed"] = 42
        self.assertFalse(fleet.valid(job, manifest, summary))

    def test_missing_history_is_never_dispatched_and_fp32_is_rejected_for_new_jobs(self):
        lane = fleet.plan("3090")
        job = fleet.choose(lane, {j.name: "pending" for j in lane})
        self.assertEqual(job.name, "s0-coom-awm")
        cfg = Experiment(job.suite, job.method, "pilot", job.seed)
        meta = dict(git=dict(commit=fleet.PIN, dirty=False, upstream="origin/" + fleet.BRANCH,
                             ahead=0, behind=0), config=json.loads(json.dumps(cfg.resolved())))
        counts = dict(agent_decisions=1600000, collected_transitions=1600000, wm_online_updates=97600,
                      actor_updates=78200, critic_updates=78200, eval_episodes=576)
        summary = dict(complete=True, classification="pilot", counts=counts)
        self.assertFalse(fleet.valid(job, meta, summary))
        bf16 = Experiment(job.suite, job.method, "pilot", job.seed, compute_dtype="bfloat16")
        meta["config"] = json.loads(json.dumps(bf16.resolved()))
        self.assertTrue(fleet.valid(job, meta, summary))

    def test_moved_ref_cannot_start_or_create_a_bundle(self):
        responses = [fleet.ORIGIN, fleet.BRANCH, "", "", "origin/" + fleet.BRANCH,
                     "\n".join([fleet.PIN, "a" * 40, "a" * 40])]
        with tempfile.TemporaryDirectory() as directory, patch.object(
                fleet.subprocess, "check_output", side_effect=responses) as git:
            with self.assertRaisesRegex(RuntimeError, "pinned"):
                fleet.refresh(Path(directory), direct=False)
            self.assertEqual(git.call_args_list[2].args[0][1:4], ["fetch", "--no-tags", "origin"])
            self.assertEqual(git.call_count, len(responses))

    def test_live_job_excludes_dispatch(self):
        job = fleet.plan("3090")[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "jobs" / job.name
            (folder / "pilot").mkdir(parents=True)
            (folder / "pid").write_text("123")
            (folder / "phase").write_text("pilot")
            args = b"bash\x00./worker.sh\x00coom\x00arrow\x00s0\x00123456789\x00"
            with patch.object(Path, "read_bytes", return_value=args):
                report = fleet.snapshot(root, fleet.plan("3090"))
            self.assertEqual(report["counts"], {"running": 1, "pending": 23})
            self.assertIsNone(report["next"])
            self.assertEqual(report["active"][job.name]["phase"], "pilot")
