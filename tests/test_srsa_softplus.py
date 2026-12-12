"""The six-scale detector's alignment and scoring contract, without downloading weights."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from TSB_AD import model_wrapper
from TSB_AD.models.SRSA import SRSA, _block_view, _normalize_window


class Probe(torch.nn.Module):
    def forward(self, values, observed, time, channel_valid):
        if not values.is_contiguous() or not observed.is_contiguous():
            raise AssertionError("Window values and masks must use the reference contiguous layout")
        return values[:, :, 0], observed.any(dim=-1)


class SoftplusTest(unittest.TestCase):
    def setUp(self):
        # Substitute a transparent, deterministic predictor for the pretrained encoder.
        self.detector = SRSA.__new__(SRSA)
        self.detector.device = torch.device("cpu")
        self.detector.bf16 = False
        self.detector.window_size = 4
        self.detector.step_size = 3
        self.detector.model = Probe()

    def test_fixed_readout(self):
        x = np.array([0., 1., 4., 2., 9., 8., 8., 1., 2., 20., 7.], np.float32)
        aligned = []
        for scale in (1, 2, 4, 8, 16, 32):
            blocks = [x[i:i+scale] for i in range(0, len(x), scale)]
            means = np.array([np.mean(b, dtype=np.float64) for b in blocks], np.float32)
            width = min(4, len(means))
            final = len(means) - width
            starts = sorted(set([*range(0, final + 1, 3), final]))
            evidence = [[] for _ in means]
            for start in starts:
                w = means[start:start+width]
                lo, med, hi = np.quantile(w, [.25, .5, .75])
                spread = max(.001, (hi-lo)/1.349) if hi-lo >= .001 else 1.
                normalized = np.clip((w-np.float32(med))/np.float32(spread), -30, 30)
                for index, value in enumerate(normalized, start):
                    evidence[index].append(float(value))
            mids = [i*scale+(len(b)-1)/2 for i,b in enumerate(blocks)]
            aligned.append(np.interp(np.arange(len(x)), mids, [np.mean(z) for z in evidence]))
        expected = np.logaddexp(0., aligned).mean(axis=0)
        np.testing.assert_allclose(self.detector.decision_function(x), expected, rtol=0., atol=1e-14)
        self.assertGreater(np.max(np.abs(expected - np.logaddexp(0., np.mean(aligned, axis=0)))), .01)

    def test_partial_blocks_and_missing_channels(self):
        x = np.array([[5., np.nan], [np.nan, 1.], [9., np.nan], [np.nan, np.nan], [3., 2.]], np.float32)
        view, centers = _block_view(x, 2)
        np.testing.assert_equal(centers, [.5, 2.5, 4.])
        np.testing.assert_equal(view, [[5., 1.], [9., np.nan], [3., 2.]])
        norm, mask = _normalize_window(np.array([[1., np.nan], [1., np.nan]], np.float32))
        np.testing.assert_equal(norm, np.zeros((2, 2)))
        np.testing.assert_equal(mask, [[True, False], [True, False]])
        scores = self.detector.fit(x).decision_scores_
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(scores[3], 0.)
        np.testing.assert_allclose(self.detector.decision_function([3.]), [np.log(2.)])

    def test_official_unsupervised_dispatch(self):
        self.assertIn("SRSA", model_wrapper.Unsupervise_AD_Pool)
        self.assertNotIn("SRSA", model_wrapper.Semisupervise_AD_Pool)
        x = np.arange(8, dtype=np.float32)
        with patch("TSB_AD.models.SRSA.SRSA", return_value=self.detector):
            actual = model_wrapper.run_Unsupervise_AD("SRSA", x)
        np.testing.assert_equal(actual, self.detector.decision_function(x))

    def test_column_major_csv_input(self):
        x = np.asfortranarray(np.arange(36, dtype=np.float32).reshape(12, 3))
        self.assertTrue(x.flags.f_contiguous and not x.flags.c_contiguous)
        masks = np.ones_like(x, dtype=bool, order="F")
        logits, valid = self.detector._predict_batch([(x, masks), (x, masks)])
        np.testing.assert_equal(logits, np.stack((x[:, 0], x[:, 0])))
        self.assertTrue(valid.all())
        np.testing.assert_equal(self.detector.decision_function(x), self.detector.decision_function(x.copy(order="C")))


if __name__ == "__main__":
    unittest.main()
