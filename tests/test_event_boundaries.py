"""An anomaly touching a series boundary should be scored like an interior one."""
import unittest

import numpy as np

from TSB_AD.evaluation.basic_metrics import basic_metricor


class EventBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.grader = basic_metricor()

    def test_detection_backfills_the_first_sample_and_counts_latency(self):
        labels = np.array([1, 1, 1, 0, 1, 0])
        pred = np.array([0, 0, 1, 0, 0, 0])
        adjusted, latency = self.grader._adjust_predicts(
            pred, labels, pred=pred, calc_latency=True
        )
        np.testing.assert_array_equal(adjusted, [1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(latency, 2 / (1 + 1e-4))
        np.testing.assert_array_equal(pred, [0, 0, 1, 0, 0, 0])

    def test_point_f1_includes_initial_anomaly(self):
        labels = np.array([1, 1, 0, 0])
        pred = np.array([0, 1, 0, 0])
        self.assertEqual(self.grader.metric_PointF1PA(labels, pred, preds=pred), 1)
        self.assertEqual(self.grader.metric_PointF1PA(labels, pred), 1)

    def test_final_event_has_an_inclusive_end(self):
        labels = np.array([0, 1, 1, 0, 1])
        self.assertEqual(self.grader._get_events(labels), {1: (1, 2), 2: (4, 4)})

    def test_detection_at_last_position_counts_with_or_without_padding(self):
        for width in (1, 2):
            labels = np.array([0, 0] + [1] * width)
            pred = np.zeros_like(labels)
            pred[-1] = 1
            with self.subTest(width=width):
                score = self.grader.metric_EventF1PA(labels, pred, preds=pred)
                padded_pred = np.append(pred, 0)
                reference = self.grader.metric_EventF1PA(
                    np.append(labels, 0), padded_pred, preds=padded_pred
                )
                self.assertGreater(reference, 0.99)
                self.assertEqual(score, reference)
