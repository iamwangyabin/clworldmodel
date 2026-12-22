# SPDX-License-Identifier: Apache-2.0
"""Coverage and exclusive ownership of the three-seed amendment, without training."""
import itertools
import unittest

from clworldmodel.suites.spec import COURSES, METHODS
from scripts import paper_fleet as fleet, paper_musa_fleet as musa


class TestReuse(unittest.TestCase):
    def setUp(self):
        self.sources = {}
        for host in ("4090-1", "4090-2", "3080"):
            states = {j.name: "pending" for j in fleet.initial_plan(host)}
            self.sources[host] = dict(host=host, paused=True, states=states)
        self.sources["3080"]["states"]["s0-atari-dv3"] = "running"
        self.sources["4090-1"]["states"]["s0-coinrun-dream_rehearsal"] = "running"
        self.sources["4090-2"]["states"]["s0-atari-packnet"] = "running"

    def test_new_matrix(self):
        cuda = [j.record() for host in fleet.LANES for j in fleet.plan(host)]
        cloud = musa.revised_jobs(self.sources)
        entries = cuda + cloud
        self.assertEqual([len(fleet.plan(h)) for h in fleet.LANES], [4, 4, 24, 3])
        self.assertEqual(len(cloud), 18)
        self.assertEqual(len({j["unit"] for j in entries}), 53)
        expected = {(s, m, seed) for s, m, seed in itertools.product(
            COURSES, METHODS, [123456789, 1337, 31337])
            if s == "coom" or m not in ("dv3", "arrow", "awm")}
        expected.remove(("atari", "dream_rehearsal", 123456789))
        self.assertEqual({(j["suite"], j["method"], j["seed"]) for j in entries}, expected)
        self.assertEqual(len(entries), len(expected))
        old = [j for j in entries if j["compute_dtype"] == "float32"]
        self.assertEqual([j["unit"] for j in old], ["s0-coom-arrow"])
        self.assertEqual(old[0]["commit"], fleet.LEGACY_PIN)
        new = [j for j in entries if j["compute_dtype"] == "bfloat16"]
        self.assertEqual(len(new), 52)
        self.assertEqual({j["commit"] for j in new}, {fleet.PIN})
        live = {j["unit"]: j for j in musa.allocate(self.sources["3080"])
                if j["slot"] < 3 and j["method"] in ("er", "dream_rehearsal")
                and j["unit"] != "s0-atari-dream_rehearsal"}
        first = {(j["gpu"], j["lane"]) for j in cloud if j["wave"] < 2}
        self.assertEqual(first, set(itertools.product(range(8), range(2))))
        self.assertEqual([j for j in cloud if j["unit"] in live], list(live.values()))
        for job in cloud:
            if job["wave"] == 2:
                self.assertIn((job["gpu"], job["lane"]), first)
                self.assertEqual(job["lane"], 0)
            self.assertEqual(job["commit"], musa.PIN)

    def test_no_duplicate_transfer(self):
        for name in ("4090-1", "4090-2"):
            self.sources[name]["paused"] = False
            with self.assertRaises(ValueError):
                musa.revised_jobs(self.sources)
            self.sources[name]["paused"] = True
        self.sources["4090-2"]["states"]["s2-coinrun-ewc"] = "running"
        with self.assertRaises(ValueError):
            musa.revised_jobs(self.sources)
