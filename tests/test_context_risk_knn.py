"""Fast tests for the TSB-AD adapter and the risk integral. No model downloads."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
from TSB_AD.model_wrapper import Semisupervise_AD_Pool, run_Semisupervise_AD
from TSB_AD.models import ContextRiskKNN as ctx


class TestContextRiskKNN(unittest.TestCase):
    def test_dispatch_and_univariate_contract(self):
        name = "ContextRiskKNN"
        self.assertIn(name, Semisupervise_AD_Pool)
        hp = Optimal_Uni_algo_HP_dict[name]
        signal = np.arange(24, dtype=float)[:, None]
        expected = np.arange(24, dtype=np.float32) / 24
        with patch.object(ctx, "_score", return_value=expected) as score:
            out = run_Semisupervise_AD(name, signal[:6], signal, **hp)
            np.testing.assert_array_equal(out, expected)
            x, prefix, _ = score.call_args.args
            np.testing.assert_array_equal(x, signal[:, 0])
            self.assertEqual(prefix, 6)
            model = ctx.ContextRiskKNN().fit(signal[:6])
            self.assertIs(model.decision_function(signal), model.decision_scores_)

    def test_invalid_input_or_output(self):
        model = ctx.ContextRiskKNN()
        with self.assertRaises(RuntimeError):
            model.decision_function([1, 2, 3])
        for x in ([], [1, np.inf], [np.nan], np.ones((3, 2))):
            with self.assertRaises(ValueError):
                model.fit(x)
        model.fit([1, 2])
        with self.assertRaises(ValueError):
            model.decision_function([1, 2])
        for result in (np.ones(2), np.array([1, 2, np.nan])):
            with patch.object(ctx, "_score", return_value=result):
                with self.assertRaises(FloatingPointError):
                    model.decision_function([1, 2, 3])

    def test_offline_weights_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                ctx._checkpoint("p9c", tmp)
            (Path(tmp) / "p9c.pt").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                ctx._checkpoint("p9c", tmp)

    @torch.inference_mode()
    def test_window_exposure(self):
        p = torch.tensor([0.25, 0.75, 0.25, 0.875, 0.125])
        torch.testing.assert_close(ctx.exposure(p, 1), p.double())
        expected = torch.tensor([0.75, 1.0, 0.875], dtype=torch.float64)
        torch.testing.assert_close(ctx.exposure(p, 3), expected)

    @torch.inference_mode()
    def test_integral_ties_exclusion_and_repeated_candidates(self):
        # Reference risks 1/4, 1/4, 3/4. The first query excludes
        # the closest candidate. The second excludes the two lower-risk ones.
        costs = torch.tensor([[1., 4., 2.], [4., 5., 2.]])
        eligible = torch.tensor([[False, True, True], [False, False, True]])
        cap = ctx.abstain(costs, eligible)
        torch.testing.assert_close(cap, torch.tensor([10., 4.]).sqrt())
        d = costs.masked_fill(~eligible, torch.inf)
        risk = torch.tensor([0.25, 0.25, 0.75])
        # First query stays at its cap until the 3/4 threshold.
        expected = torch.stack([0.75 * cap[0] + 0.25 * 2, cap[1]])
        torch.testing.assert_close(ctx.integral(d, cap, ctx.sorted_risks(risk)), expected)
        # Re-list an existing item without changing the physical fallback grid.
        order = [2, 1, 1, 0, 2]
        again = ctx.integral(d[:, order], cap, ctx.sorted_risks(risk[order]))
        torch.testing.assert_close(again, expected)

        # Integrate from the distance side as an independent cross-check.
        # At a fixed distance, use the lowest risk among affordable references.
        costs = torch.tensor([[0.5, 3.0, 1.5, 2.5], [2.0, 1.0, 0., 4.]])
        risks = torch.tensor([0.75, 0.0, 0.25, 1.0])
        valid = torch.tensor([[True, True, True, True], [True, False, True, True]])
        cap = ctx.abstain(costs, valid)
        actual = ctx.integral(costs.masked_fill(~valid, torch.inf), cap, ctx.sorted_risks(risks))
        for row, ok, limit, got in zip(costs, valid, cap, actual):
            points = sorted({0., float(limit)} | {float(x) for x in row[ok] if x < limit})
            area = 0.
            for left, right in zip(points, points[1:]):
                active = risks[ok & (row <= left)].tolist()
                area += (right - left) * min(active, default=1.)
            self.assertAlmostEqual(float(got), area, places=6)


if __name__ == "__main__":
    unittest.main()
