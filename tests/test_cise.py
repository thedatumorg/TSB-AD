"""Contract tests for CISE. No downloads, pretrained models or benchmark labels."""

import unittest

import numpy as np
from sklearn.exceptions import NotFittedError

from TSB_AD import HP_list, model_wrapper
from TSB_AD.models.base import BaseDetector
from TSB_AD.models.CISE import CISE


class CISETest(unittest.TestCase):
    def test_dispatch_and_prefix_scores(self):
        self.assertIn("CISE", model_wrapper.Semisupervise_AD_Pool)
        self.assertNotIn("CISE", model_wrapper.Unsupervise_AD_Pool)
        self.assertIs(model_wrapper.run_CISE, model_wrapper.run_CISE_Semisupervised)
        self.assertEqual(HP_list.Optimal_Uni_algo_HP_dict["CISE"], {})
        self.assertEqual(HP_list.Optimal_Multi_algo_HP_dict["CISE"], {})
        x = np.sin(np.arange(384) / 7.0)
        prefix = x[:192]
        detector = CISE().fit(prefix)
        self.assertIsInstance(detector, BaseDetector)
        expected = detector.decision_function(prefix)
        np.testing.assert_array_equal(detector.decision_scores_, expected)
        score = detector.decision_function(x)
        self.assertEqual(score.shape, x.shape)
        self.assertTrue(np.isfinite(score).all())
        result = model_wrapper.run_Semisupervise_AD(
            "CISE", prefix[:, None], x[:, None], **HP_list.Optimal_Uni_algo_HP_dict["CISE"]
        )
        np.testing.assert_array_equal(result, score)
        np.testing.assert_array_equal(detector.predict(x), score > detector.threshold_)
        np.testing.assert_array_equal(detector.decision_scores_, expected)

    def test_multichannel_inputs(self):
        rng = np.random.default_rng(12)
        mixed = rng.standard_normal((384, 5))
        mixed[:, -1] = 1.0
        for x in (mixed, np.ones((384, 2))):
            original = x.copy()
            first = model_wrapper.run_CISE(x[:200], x)
            self.assertEqual(first.shape, (len(x),))
            self.assertTrue(np.isfinite(first).all())
            second = CISE(contamination=0.2).fit(x[:200]).decision_function(x)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(x, original)

    def test_invalid_inputs(self):
        x = np.arange(160.0)
        with self.assertRaises(NotFittedError):
            CISE().decision_function(x)
        for bad in (x[:0], x[:99], x[:, None, None], np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                CISE().fit(bad)
        detector = CISE().fit(x)
        for bad in (x[:0], np.column_stack([x, x]), np.full_like(x, np.inf)):
            with self.assertRaises(ValueError):
                detector.decision_function(bad)


if __name__ == "__main__":
    unittest.main()
