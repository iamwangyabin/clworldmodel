# SPDX-License-Identifier: Apache-2.0
"""Fixed input tests retained from the project CoinRun integration c10ee13."""
import unittest
import pickle
from unittest import mock
import importlib.util

vendor_available = importlib.util.find_spec("gymnasium") is not None
if vendor_available:
    import numpy as np
    from clworldmodel.environments.coinrun import CoinRunFactory, CoinRunEnv, COINRUN_TASKS


class FakeNative:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.index = 0
        self.closed = False
    def observe(self):
        return (np.array([10. if self.index == 2 else 0.], dtype=np.float32),
                {"rgb": np.full((1,64,64,3), self.index, np.uint8)},
                np.array([self.index in (0,2)]))
    def act(self, actions):
        self.index += 1
    def close(self):
        self.closed = True


@unittest.skipUnless(vendor_available, "requires pinned vendor dependencies")
class CoinRunAdapterTests(unittest.TestCase):
    def test_factory_pickle_and_native_flags_match_published_variants(self):
        for name in COINRUN_TASKS:
            factory = CoinRunFactory(name)
            self.assertEqual(pickle.loads(pickle.dumps(factory)), factory)
            flags = factory.options
            self.assertEqual(flags["use_backgrounds"], "+NB" not in name)
            self.assertEqual(flags["restrict_themes"], "+RT" in name)
            self.assertEqual(flags["use_generated_assets"], "+GA" in name)
            self.assertEqual(flags["use_monochrome_assets"], "+MA" in name)
            self.assertEqual(flags["center_agent"], "+CA" not in name)
            self.assertEqual(factory.action_count, 15)
            self.assertEqual(factory.dummy_previous_action, 4)
        with self.assertRaises(ValueError):
            CoinRunFactory("CoinRun+unknown")
        with self.assertRaises(ValueError):
            CoinRunFactory("CoinRun").prepare(4, 1)

    def test_lazy_seeded_constructor_same_step_reset_and_exact_episode_reseed(self):
        with mock.patch("clworldmodel.environments.coinrun._native_environment", side_effect=FakeNative) as build:
            env = CoinRunEnv(CoinRunFactory("CoinRun"))
            build.assert_not_called()
            with self.assertRaises(ValueError):
                env.reset()
            obs, info = env.reset(seed=2**32 - 1)
            first = env._native
            self.assertEqual(build.call_args.kwargs["rand_seed"], 2**31 - 1)
            self.assertEqual(build.call_args.kwargs["num_threads"], 0)
            self.assertEqual(obs.shape, (64,64,3))
            self.assertEqual(obs.dtype, np.uint8)
            _, reward, term, trunc, _ = env.step(4)
            self.assertFalse(term)
            reset_obs, reward, term, trunc, _ = env.step(7)
            self.assertEqual(reward, 10.)
            self.assertTrue(term)
            self.assertFalse(trunc)
            obs, _ = env.reset()
            np.testing.assert_array_equal(obs, reset_obs)
            self.assertEqual(first.index, 2)  # SameStep must not act/reset again.
            self.assertEqual(build.call_count, 1)
            env.reset(seed=19)
            self.assertTrue(first.closed)
            self.assertEqual(build.call_count, 2)
            with self.assertRaises(ValueError):
                env.step(15)
            env.close()
            self.assertIsNone(env._native)
