# SPDX-License-Identifier: Apache-2.0
"""Fixed tensors only. No environment or optimizer steps."""
import math
import unittest

import numpy as np
import torch

from clworldmodel.suites.spec import Experiment
from clworldmodel.suites.wm_guard import WorldGradientGuard


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.m = torch.nn.Linear(2, 1, bias=False)
        self.m.weight.data.zero_()
        self.events = []
        self.guard = WorldGradientGuard(torch.device('cpu'), self.events.append)

    def test_ordinary_update_matches_native_clip(self):
        x = torch.tensor([[1099., -3.]])
        ref = torch.nn.Parameter(torch.zeros_like(x))
        ref.grad = x.clone()
        torch.nn.utils.clip_grad_norm_([ref], 1000., error_if_nonfinite=True)
        self.guard.backward(self.m, lambda retry: self.m(x).sum())
        torch.testing.assert_close(self.m.weight.grad, ref.grad, rtol=0, atol=0)
        self.assertFalse(self.events)
        self.assertEqual(self.guard.updates, 1)

    def test_finite_gradient_with_overflowing_norm(self):
        x = torch.tensor([[3.e20, -4.e20]])
        self.assertTrue(torch.isinf(x.norm()))
        self.guard.backward(self.m, lambda retry: self.m(x).sum())
        torch.testing.assert_close(self.m.weight.grad, torch.tensor([[600., -800.]]))
        self.assertEqual([event['kind'] for event in self.events], ['wide_norm'])
        self.assertAlmostEqual(self.events[0]['norm'] / 5.e20, 1., places=6)
        self.assertEqual(self.guard.retries, 0)

    def test_true_nonfinite_gradient_retry_preserves_rng_and_unscales(self):
        draws = []
        def objective(retry):
            draws.append((np.random.randint(100000), torch.rand(3).tolist()))
            w = self.m.weight
            return w.sum() * 7 if retry else w.sqrt().sum()
        np.random.seed(79)
        torch.manual_seed(80)
        expected = [(np.random.randint(100000), torch.rand(3).tolist()) for _ in range(2)]
        np.random.seed(79)
        torch.manual_seed(80)
        self.guard.backward(self.m, objective)
        self.assertEqual(draws, [expected[0], expected[0]])
        self.assertEqual((np.random.randint(100000), torch.rand(3).tolist()), expected[1])
        torch.testing.assert_close(self.m.weight.grad, torch.full_like(self.m.weight, 7.))
        self.assertEqual(self.events[0]['bad_parameters'], ['weight'])
        self.assertEqual(self.guard.retries, 1)
        self.assertEqual(self.guard.updates, 1)

    def test_retry_clips_unscaled_global_norm_once(self):
        x = torch.tensor([[3.e13, -4.e13]])
        def objective(retry):
            return self.m(x).sum() if retry else self.m.weight.sqrt().sum()
        self.guard.backward(self.m, objective)
        torch.testing.assert_close(self.m.weight.grad, torch.tensor([[600., -800.]]))

    def test_invalid_retry_never_advances(self):
        for mode in ('gradient', 'loss'):
            def objective(retry):
                return (self.m.weight.sqrt().sum() if mode == 'gradient'
                        else self.m.weight.sum() + math.inf)
            with self.assertRaises(FloatingPointError):
                self.guard.backward(self.m, objective)
            self.assertEqual(self.events[-1]['kind'], 'failed_retry')
            self.assertEqual(self.guard.updates, 0)
            self.assertIsNone(self.m.weight.grad)

    def test_protocol_is_explicit_and_keeps_original_budgets(self):
        for method in ('er', 'ewc'):
            args = ('coinrun', method, 'pilot', 1337, 'musa')
            old = Experiment(*args, compute_dtype='bfloat16').resolved()
            new = Experiment(*args, compute_dtype='bfloat16', wm_grad_guard=True).resolved()
            self.assertNotIn('wm_grad_guard', old)
            self.assertTrue(new.pop('wm_grad_guard'))
            self.assertIn('wmguard1', new.pop('protocol'))
            old.pop('protocol')
            self.assertEqual(new['precision'].pop('wm_gradient_recovery')['retry_limit'], 1)
            self.assertEqual(new, old)
        for method, precision in [('packnet', 'bfloat16'), ('er', 'float32')]:
            with self.assertRaises(ValueError):
                Experiment('atari', method, 'pilot', 1337, 'musa', compute_dtype=precision,
                           wm_grad_guard=True)
