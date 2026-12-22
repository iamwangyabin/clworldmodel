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
