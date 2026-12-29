import unittest

import numpy as np
from TSB_AD.HP_list import Optimal_Multi_algo_HP_dict
from TSB_AD.model_wrapper import Semisupervise_AD_Pool, run_Semisupervise_AD
from TSB_AD.models.PhaseSpan import PhaseSpan


class TestPhaseSpan(unittest.TestCase):
    def test_dispatch_and_new_data(self):
        x = np.random.default_rng(19).normal(size=(310, 4))
        saved = x.copy()
        self.assertIn("PhaseSpan", Semisupervise_AD_Pool)
        score = run_Semisupervise_AD(
            "PhaseSpan", x[:105], x, **Optimal_Multi_algo_HP_dict["PhaseSpan"]
        )
        self.assertEqual(score.shape, (310,))
        self.assertTrue(np.isfinite(score).all())
        fit = PhaseSpan().fit(x[:105])
        self.assertEqual(fit.decision_scores_.shape, (105,))
        np.testing.assert_allclose(score, fit.decision_function(x))
        np.testing.assert_allclose(score[105:], fit.decision_function(x[105:]))
        np.testing.assert_array_equal(x, saved)

    def test_constant_channels_and_short_inputs(self):
        for n in (13, 128):
            x = np.ones((n, 3))
            np.testing.assert_array_equal(
                PhaseSpan().fit(x).decision_scores_, np.zeros(n)
            )
        x = np.column_stack([np.ones(190), np.arange(190) % 2])
        self.assertTrue(np.isfinite(PhaseSpan().fit(x).decision_function(x)).all())

    def test_invalid(self):
        for x in [np.zeros((0, 4)), np.array([[0.0, np.nan]]), np.arange(8)]:
            with self.assertRaises(ValueError):
                PhaseSpan().fit(x)
        with self.assertRaises(ValueError):
            PhaseSpan().fit(np.ones((10, 2))).decision_function(np.ones((7, 3)))


if __name__ == "__main__":
    unittest.main()
