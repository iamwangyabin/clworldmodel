# SPDX-License-Identifier: Apache-2.0
"""Verify final-policy reconstruction on fixed inputs. No simulator or optimizer steps."""
import gc
import importlib.util
import io
import unittest


@unittest.skipUnless(importlib.util.find_spec("wm"), "requires ARROW on the launcher module path")
class SnapshotTests(unittest.TestCase):
    def test_physical_replay_storage_including_er_boundary_and_index(self):
        import numpy as np
        import torch
        from clworldmodel.suites.spec import Experiment, METHODS
        from clworldmodel.suites.runtime import make_agent, replay_usage, sequence

        images = np.zeros((8, 64, 64, 3), dtype=np.uint8)
        for method in METHODS:
            with self.subTest(method=method), torch.no_grad():
                spec = Experiment("coom", method, "smoke", 123, "cpu")
                agent = make_agent(spec)
                for i in range(8 if method == "er" else 1):
                    agent.begin(i)
                    for _ in range(2):
                        agent.observe(sequence(images, [i] * 8, [0.] * 8, [False] * 8,
                                               [False] * 8, spec.course.actions))
                    usage = replay_usage(agent)
                    self.assertEqual(usage["slots"], 32)
                    self.assertEqual(usage["pixel_bytes"], 8 * 32 * 64 * 64 * 3)
                    self.assertEqual(usage["tensor_bytes"], 32 * (8 * (64 * 64 * 3 + 4 * 15) + 8))
                    self.assertEqual(usage["task_index_bytes"], usage["valid_slots"] * 8)
                    self.assertEqual(usage["priority_entries"], {
                        "dream_rehearsal": 32, "arrow": 16, "awm": 16}.get(method, 0))
                    if method == "er":
                        self.assertEqual(agent.replay.n, 32 - i)
                        self.assertEqual(usage["valid_slots"], 2 + i)
                        agent.boundary(None, {})
                        self.assertEqual(replay_usage(agent)["slots"], 32 + int(i < 7))
                        self.assertEqual([int(m.acts[0, 0].argmax()) for m in agent.history],
                                         list(range(min(7, i + 1))))
                del agent

    def test_all_final_policies_round_trip(self):
        import numpy as np
        import torch
        from clworldmodel.suites.spec import Experiment, METHODS
        from clworldmodel.suites.runtime import make_agent, restore_agent

        image = np.full((64, 64, 3), 23, dtype=np.uint8)
        for method in METHODS:
            with self.subTest(method=method), torch.no_grad():
                spec = Experiment("coom", method, "verify", 123456789, "cpu")
                agent = make_agent(spec)
                for i in range(len(spec.course.tasks)):
                    agent.begin(i)
                    if hasattr(agent, "prototypes"):
                        agent.prototypes.add(i, image + 7 - i)
                    if method == "packnet":
                        for mask, param in agent.masks:
                            mask.allocate(param, i, .75)
                if method == "awm":
                    for bank in agent.wm.rssm.mechanism_banks().values():
                        bank.compress_task(0, hidden_features=32)

                def trace(model):
                    policy = model.policy(False)
                    return [(policy(image, first), getattr(policy, "route", None))
                            for first in (True, False, False)]
                before = trace(agent)
                buf = io.BytesIO()
                torch.save({"config": spec.resolved(), "state": agent.state(),
                            "resumable": False,
                            "counters": {"agent_decisions": spec.resolved()["decision_budget"]}}, buf)
                del agent
                buf.seek(0)
                restored = restore_agent(spec, torch.load(buf, weights_only=True))
                self.assertEqual(trace(restored), before)
                self.assertTrue(all(not module.training for module in restored.modules().values()))
                del restored, buf
                gc.collect()
