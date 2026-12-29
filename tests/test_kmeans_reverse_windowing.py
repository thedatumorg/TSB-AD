import unittest

import numpy as np

from TSB_AD.models.KMeansAD import KMeansAD


class ReverseWindowingTest(unittest.TestCase):
    def test_overlap_gaps_and_padding(self):
        for width, stride in [(4, 1), (5, 3), (3, 3), (2, 4)]:
            with self.subTest(width=width, stride=stride):
                model = KMeansAD(k=1, window_size=width, stride=stride)
                model.padding_length = stride - 1
                scores = np.array([1., np.nan, 3., 8.])
                length = (len(scores) - 1) * stride + width + model.padding_length
                expected = []
                for t in range(length):
                    active = [
                        v for i, v in enumerate(scores)
                        if i * stride <= t < i * stride + width and not np.isnan(v)
                    ]
                    expected.append(np.mean(active) if active else 0.)
                np.testing.assert_allclose(model._custom_reverse_windowing(scores), expected)

    def test_nonfinite_scores_do_not_leak_into_later_windows(self):
        model = KMeansAD(k=1, window_size=2, stride=1)
        scores = np.array([np.inf, 1., 3., np.nan, np.nan])
        expected = np.nan_to_num([np.inf, np.inf, 2., 3., 0., 0.])
        np.testing.assert_allclose(model._custom_reverse_windowing(scores), expected)
