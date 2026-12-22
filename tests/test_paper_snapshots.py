# SPDX-License-Identifier: Apache-2.0
"""Verify final-policy reconstruction on fixed inputs. No simulator or optimizer steps."""
import gc
import importlib.util
import io
import unittest


@unittest.skipUnless(importlib.util.find_spec("wm"), "requires ARROW on the launcher module path")
class SnapshotTests(unittest.TestCase):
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
