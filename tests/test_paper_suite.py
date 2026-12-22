# SPDX-License-Identifier: Apache-2.0
"""Fixed inputs only. Never starts a game or an optimizer."""
import unittest

from clworldmodel.suites.spec import Experiment
from clworldmodel.evaluation.metrics import boundary_retention


class ScheduleTests(unittest.TestCase):
    def test_exact_budgets_and_splits(self):
        spec = Experiment("coom", "arrow", "pilot", 42)
        self.assertEqual(len(spec.course.tasks), 8)
        self.assertEqual(spec.course.actions, 12)
        self.assertEqual(spec.budget.blocks * spec.budget.decisions, 200000)
        self.assertEqual(spec.budget.decisions % spec.budget.length, 0)
        self.assertEqual(spec.budget.length * spec.budget.slots, 524288)
        seeds = [spec.seed_for(split, task, episode)
                 for split in ("train", "eval", "selection", "action")
                 for task in range(8) for episode in range(5)]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(spec.seed_for("train", 0, 0), seeds[0])
        for key, value in (("method", "other"), ("profile", "official"),
                           ("seed", True), ("seed", -1), ("suite", "unknown")):
            with self.assertRaises(ValueError):
                Experiment(**{**vars(spec), key: value})

    def test_retention_never_fills_future_cells(self):
        result = boundary_retention([[5], [3, 7], [1, 9, 2]])
        self.assertEqual(result["per_task_forgetting"], [4, -2, 0])
        self.assertEqual(result["final_average"], 4)
        self.assertAlmostEqual(result["mean_forgetting"], 2 / 3)
        for rows in ([], [[1, 2]], [[1], [1]], [[float("nan")]]):
            with self.assertRaises(ValueError):
                boundary_retention(rows)

    def test_replay_actions_align_with_post_action_images(self):
        import numpy as np
        from clworldmodel.suites.runtime import sequence
        frames = np.arange(4, dtype=np.uint8)[:, None, None, None] * np.ones(
            (4, 64, 64, 3), dtype=np.uint8)
        values = sequence(frames, [0, 11, 8, 4], [1, 2, 3, 4],
                          [False, True, False, False], [True, False, True, False], 12)
        a, x, r, c, first = values
        self.assertEqual(tuple(a.shape), (4, 1, 12))
        self.assertEqual(x[:, 0, 0, 0, 0].tolist(), [0, 1, 2, 3])
        self.assertEqual(r.flatten().tolist(), [1, 2, 3, 4])
        self.assertEqual(c.flatten().tolist(), [1, 0, 1, 1])
        self.assertEqual(first.flatten().tolist(), [1, 0, 1, 0])

    def test_three_courses(self):
        for suite, n, actions in (("coom", 8, 12), ("atari", 6, 18), ("coinrun", 6, 15)):
            for method in ("arrow", "dv3", "dream_rehearsal", "er", "ewc", "packnet"):
                run = Experiment(suite, method, "smoke", 42)
                self.assertEqual(len(run.course.tasks), n)
                self.assertEqual(run.course.actions, actions)
                self.assertEqual(run.resolved()["decision_budget"], 16 * n)
                self.assertFalse(run.resolved()["agent_receives_task_id_at_inference"])

    def test_packnet_old_mask_and_free_coordinates(self):
        import torch
        from clworldmodel.suites.controls import Owner
        weight = torch.arange(1., 9.).reshape(2, 4)
        mask = Owner(weight)
        mask.allocate(weight, 0, .75)
        old = mask.owner == 0
        self.assertEqual(int(old.sum()), 2)
        self.assertTrue(torch.equal(weight[old], torch.tensor([7., 8.])))
        weight[~old] = 3.
        mask.route = 0
        self.assertTrue(torch.equal(mask(weight), weight * old))
        mask.route = None
        self.assertTrue(torch.equal(mask(weight), weight))
        mask.allocate(weight, 1, .75)
        self.assertTrue(torch.equal(mask.owner == 0, old))

    def test_prototypes_are_training_only_and_stop_after_two(self):
        import numpy as np
        from clworldmodel.suites.controls import Prototypes
        proto = Prototypes(3)
        black = np.zeros((64, 64, 3), dtype=np.uint8)
        white = black + 255
        proto.add(0, black)
        proto.add(1, white)
        classifier = proto.classifier()
        self.assertEqual(classifier(black, True), 0)
        self.assertEqual(classifier(black, False), 0)
        self.assertEqual(classifier(white, False), 0)
        self.assertEqual(classifier(white, True), 1)
        self.assertEqual(proto.count.tolist(), [1, 1, 0])

    def test_v4_and_planning_profiles(self):
        for suite in ("coom", "atari", "coinrun"):
            spec = Experiment(suite, "awm", "smoke", 31)
            self.assertEqual(spec.budget.depth * 8 * 4 * 4, 4096)
            opt = spec.options
            self.assertEqual(opt["router_version"], 4)
            self.assertEqual(opt["current_batch_n"] + opt["memory_batch_n"], spec.budget.batch_size)
            self.assertTrue(opt["component_gradient_projection"])
            self.assertTrue(opt["uses_shared_prediction_heads"])
            self.assertEqual(len(opt["fractions"]), 4)
            pwm = Experiment(suite, "pwm", "smoke", 31)
            self.assertGreater(pwm.options["population"], pwm.options["elites"])
            self.assertEqual(pwm.options["experts_per_task"], 4)
            self.assertEqual(pwm.course.actions, spec.course.actions)

    def test_progressive_frozen_and_discrete_elites(self):
        import torch
        from clworldmodel.suites.pwm import Dynamics, elite_distribution
        model = Dynamics(16, 12, 4, 2)
        model.expand()
        model.expand()
        self.assertEqual(len(model.experts), 4)
        self.assertTrue(all(not p.requires_grad for p in model.experts[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.experts[-1].parameters()))
        obs = torch.zeros(2, 16)
        z, weights = model(obs, torch.eye(12)[:2], 0)
        self.assertEqual(weights.shape, (2, 2))
        self.assertEqual(z.shape, obs.shape)
        choices = torch.tensor([[0, 1], [0, 1], [1, 0]])
        probs = elite_distribution(choices, torch.tensor([5., 3., 1.]), 2, 12)
        self.assertEqual(tuple(probs.shape), (2, 12))
        self.assertEqual(probs.argmax(-1).tolist(), [0, 1])
        torch.testing.assert_close(probs.sum(-1), torch.ones(2))

    def test_frozen_evaluation_restores_modes_rng_and_seeds(self):
        import random
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import torch
        import numpy as np
        from clworldmodel.suites.runtime import evaluate
        module = torch.nn.Linear(1, 1)
        spec = Experiment("coom", "arrow", "verify", 1, "cpu")
        agent = SimpleNamespace(spec=spec, modules=lambda: {"wm": module})
        def policy(stochastic):
            self.assertFalse(module.training)
            self.assertFalse(stochastic)
            self.assertFalse(torch.is_grad_enabled())
            random.random()
            np.random.rand()
            torch.rand(1)
            return lambda x, start: 0
        agent.policy = policy
        env = Mock(reset_frames=0)
        env.step.return_value = (None, 2., True, False, {"raw_frames": 3})
        numpy, python, tensor = np.random.get_state(), random.getstate(), torch.get_rng_state()
        counts = Counter()
        with patch("clworldmodel.suites.runtime.open_task", return_value=(env, None)) as build:
            result = evaluate(agent, 0, counts)
        self.assertEqual(result["raw_mean"], 2.)
        build.assert_called_once_with(spec, 0, "eval", 0)
        env.close.assert_called_once_with()
        self.assertTrue(module.training)
        self.assertEqual(counts["agent_decisions"], 0)
        self.assertEqual(counts["eval_decisions"], 1)
        self.assertEqual(python, random.getstate())
        np.testing.assert_equal(numpy, np.random.get_state())
        self.assertTrue(torch.equal(tensor, torch.get_rng_state()))

    def test_diagnostic_only_records_input_digest_and_executed_actions(self):
        import hashlib
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import numpy as np
        from clworldmodel.suites.runtime import evaluate

        spec = Experiment("coom", "dv3", "verify", 17, "cpu")
        agent = SimpleNamespace(spec=spec, modules=dict, policy=lambda _: lambda frame, first: 3)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        env = Mock(reset_frames=0)
        env.step.return_value = (None, -1., True, False, {"raw_frames": 2})
        steps = []
        with patch("clworldmodel.suites.runtime.open_task", return_value=(env, image)):
            trace_result = evaluate(agent, 0, Counter(), trace=steps)
            self.assertEqual(trace_result, evaluate(agent, 0, Counter()))
        self.assertEqual(steps, [{"rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                                  "action": 3, "reward": -1., "frames": 2, "route": None}])

    def test_exact_policy_check_rejects_different_actions_routes_and_inputs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import numpy as np
        from clworldmodel.suites.runtime import save_inputs, replay_inputs

        spec = Experiment("coom", "pwm", "verify", 31, "cpu")
        expected = [1, 2]
        def policy(stochastic):
            self.assertFalse(stochastic)
            def act(frame, first):
                act.route = expected[1]
                return expected[0] if first else int(frame[0, 0, 0])
            return act
        agent = SimpleNamespace(spec=spec, modules=dict, policy=policy)
        frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in (0, 4)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.npz"
            digest = save_inputs(path, [(frames[0], 1, 2), (frames[1], 4, 2)])
            self.assertEqual(replay_inputs(agent, 0, path, digest), 2)
            for expected[:] in ([0, 2], [1, 3]):
                with self.assertRaisesRegex(ValueError, "decision 0"):
                    replay_inputs(agent, 0, path, digest)
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay_inputs(agent, 0, path, "0" * 64)

    def test_checkpoint_rejects_changed_schedule(self):
        from clworldmodel.suites.runtime import check_snapshot
        spec = Experiment("atari", "dv3", "verify", 1, "cpu")
        payload = {"config": spec.resolved(), "resumable": False, "counters": {
            "agent_decisions": spec.resolved()["decision_budget"]}}
        check_snapshot(spec, payload)
        with self.assertRaises(ValueError):
            check_snapshot(Experiment("coinrun", "dv3", "verify", 1, "cpu"), payload)
        payload["counters"]["agent_decisions"] -= 1
        with self.assertRaises(ValueError):
            check_snapshot(spec, payload)
