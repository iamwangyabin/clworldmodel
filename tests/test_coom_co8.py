# SPDX-License-Identifier: Apache-2.0
"""Fixed-input checks against the pinned COOM wrappers. No engine is started."""

from __future__ import annotations

import importlib.util
import json
import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("COOM"), "requires the COOM checkout")
class CO8Tests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from clworldmodel.reference import coom

        self.np = np
        self.coom = coom

    def test_upstream_course_and_action_order(self):
        with patch("COOM.env.scenario.vzd.DoomGame", side_effect=AssertionError):
            spec = json.loads(json.dumps(self.coom.inspect_co8()))
        self.assertEqual(spec["scenarios"], [
            "pitfall", "arms_dealer", "hide_and_seek", "floor_is_lava",
            "chainsaw", "raise_the_roof", "run_and_gun", "health_gathering",
        ])
        self.assertEqual(spec["actions"], [
            [left, right, forward, execute]
            for left, right in ((False, False), (False, True), (True, False))
            for forward in (False, True) for execute in (False, True)
        ])
        self.assertEqual(len(spec["asset_sha256"]), 16)
        self.assertEqual(spec["upstream_commit"], self.coom.UPSTREAM)
        with patch.object(self.coom, "UPSTREAM", "0" * 40):
            with self.assertRaisesRegex(ValueError, "commit"):
                self.coom.inspect_co8()
        self.assertEqual(spec["frame_skip"], 4)
        self.assertEqual(spec["image_shape"], [64, 64, 3])

    def test_worker_configuration(self):
        task = self.coom.CO8Task(7, seed=12, action_seed=13)
        self.assertEqual(pickle.loads(pickle.dumps(task)), task)
        self.assertEqual(task.resolved()["scenario"], "health_gathering")
        self.assertEqual(task.resolved()["action_seed"], 13)
        for args in ((-1, 0, 0), (8, 0, 0), (True, 0, 0), (0, -1, 0), (0, 1, 2**32)):
            with self.assertRaises(ValueError):
                self.coom.CO8Task(*args)

    def test_all_native_constructors_without_engine(self):
        for index in range(8):
            with self.subTest(index=index), patch("COOM.env.scenario.vzd.DoomGame") as game:
                engine = game.return_value
                engine.get_screen_width.return_value = 160
                engine.get_screen_height.return_value = 120
                task = self.coom.CO8Task(index, seed=131, action_seed=41)
                env = task()
                self.addCleanup(env.close)
                engine.set_seed.assert_called_once_with(131)
                engine.set_screen_resolution.assert_not_called()
                self.assertEqual(env.action_space.n, 12)
                self.assertEqual(env._env.unwrapped.frame_skip, 4)
                self.assertEqual(env.observation_space.shape, (64, 64, 3))
                self.assertEqual(env.observation_space.dtype, self.np.uint8)
                self.assertIn("/" + task.resolved()["scenario"] + "/default.wad",
                              engine.set_doom_scenario_path.call_args.args[0])
                engine.new_episode.assert_not_called()
                engine.advance_action.assert_not_called()

    def test_all_native_reward_wrappers_with_fixed_engine_outputs(self):
        np = self.np
        frame = np.full((3, 120, 160), 127, dtype=np.uint8)
        state = SimpleNamespace(screen_buffer=frame, game_variables=np.zeros(16))
        for index in range(8):
            with self.subTest(index=index), patch("COOM.env.scenario.vzd.DoomGame") as game:
                engine = game.return_value
                engine.get_screen_width.return_value = 160
                engine.get_screen_height.return_value = 120
                engine.get_episode_time.side_effect = [0, 4, 4, 8, 8, 10]
                engine.get_game_variable.return_value = 0
                engine.get_state.side_effect = [state, state, state, None]
                engine.is_player_dead.return_value = False
                engine.is_episode_finished.side_effect = [False, False, True]
                env = self.coom.CO8Task(index, seed=4, action_seed=5)()
                self.addCleanup(env.close)
                pixels, _ = env.reset()
                self.assertTrue(env.observation_space.contains(pixels))
                for action in (0, 11, 5):
                    pixels, reward, done, truncated, info = env.step(action)
                    engine.advance_action.assert_called_with(4)
                    engine.set_action.assert_called_with(self.coom.build_multi_discrete_actions()[action])
                    self.assertTrue(env.observation_space.contains(pixels))
                    self.assertTrue(np.isfinite(reward))
                    self.assertFalse(truncated)
                    self.assertEqual(done, action == 5)
                    if done:
                        self.assertFalse(pixels.any())
                        self.assertEqual(info["raw_frames"], 2)
                        self.assertTrue(0 <= info["success"] <= 1)
                    else:
                        self.assertEqual(info, {"raw_frames": 4})

    def test_worker_boundaries_and_metadata(self):
        np = self.np
        with patch("COOM.env.scenario.vzd.DoomGame") as game:
            engine = game.return_value
            engine.get_screen_width.return_value = 160
            engine.get_screen_height.return_value = 120
            engine.get_episode_time.side_effect = [50, 52]
            env = self.coom.CO8Task(7, seed=11, action_seed=17)()
            self.addCleanup(env.close)
            with self.assertRaises(self.coom.gym.error.ResetNeeded):
                env.step(0)
            with self.assertRaises(ValueError):
                env.reset(seed=12)
            frame = np.ones((120, 160, 3), dtype=np.uint8)
            metadata = {"seq_idx": 7, "task_id": 7}
            with patch.object(env._env, "reset", return_value=(frame, metadata)):
                pixels, info = env.reset()
            self.assertTrue(env.observation_space.contains(pixels))
            self.assertEqual(info, {})
            for invalid in (-1, 12, True):
                with self.assertRaises(ValueError):
                    env.step(invalid)
            result = (np.zeros(frame.shape, dtype=np.float32), -0.25, True, False, metadata)
            with patch.object(env._env, "step", return_value=result) as step:
                pixels, reward, done, truncated, info = env.step(np.int64(11))
            step.assert_called_once_with(11)
            self.assertTrue(env.observation_space.contains(pixels))
            self.assertFalse(pixels.any())
            self.assertEqual((reward, done, truncated), (-0.25, True, False))
            self.assertEqual(info, {"raw_frames": 2, "success_metric": 0.0, "success": 0.0})
            with self.assertRaises(self.coom.gym.error.ResetNeeded):
                env.step(0)

    def test_image_contract_and_terminal_fallback(self):
        np = self.np
        frame = np.full((120, 160, 3), [15, 35, 240], dtype=np.uint8)
        pixels = self.coom.rgb64(frame, terminal=False)
        self.assertEqual(pixels.shape, (64, 64, 3))
        self.assertEqual(pixels[12, 17].tolist(), [15, 35, 240])
        missing = np.zeros(frame.shape, dtype=np.float32)
        terminal = self.coom.rgb64(missing, terminal=True)
        self.assertEqual(terminal.dtype, np.uint8)
        self.assertFalse(terminal.any())
        for bad, done in ((missing, False), (missing + 1, True), (frame[:, :, 0], False)):
            with self.assertRaises(ValueError):
                self.coom.rgb64(bad, terminal=done)
