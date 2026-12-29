"""
This function is adapted from [TimeEval-algorithms] by [CodeLionX&wenig]
Original source: [https://github.com/TimeEval/TimeEval-algorithms]
"""

from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.cluster import KMeans
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from ..utils.utility import zscore

class KMeansAD(BaseEstimator, OutlierMixin):
    def __init__(self, k, window_size, stride, n_jobs=1, normalize=True):
        self.k = k
        self.window_size = window_size
        self.stride = stride
        self.model = KMeans(n_clusters=k)
        self.padding_length = 0
        self.normalize = normalize

    def _preprocess_data(self, X: np.ndarray) -> np.ndarray:
        flat_shape = (X.shape[0] - (self.window_size - 1), -1)  # in case we have a multivariate TS
        slides = sliding_window_view(X, window_shape=self.window_size, axis=0).reshape(flat_shape)[::self.stride, :]
        self.padding_length = X.shape[0] - (slides.shape[0] * self.stride + self.window_size - self.stride)
        print(f"Required padding_length={self.padding_length}")
        if self.normalize: slides = zscore(slides, axis=1, ddof=1)
        return slides

    def _custom_reverse_windowing(self, scores: np.ndarray) -> np.ndarray:
        print("Reversing window-based scores to point-based scores:")
        print(f"Before reverse-windowing: scores.shape={scores.shape}")
        # Windows covering point t start in (t - window_size, t].
        length = self.stride * (len(scores) - 1) + self.window_size
        points = np.arange(length)
        first = np.maximum((points - self.window_size) // self.stride + 1, 0)
        stop = np.minimum(points // self.stride + 1, len(scores))

        # With at most b overlapping windows, an interior slice has size
        # b or b-1. It is a suffix of one block, a prefix of the next, or
        # both. At the edges the slice is truncated at the first/last score.
        # This avoids subtracting large cumulative sums after an outlier.
        b = (self.window_size + self.stride - 1) // self.stride
        b = max(1, min(b, len(scores)))
        blocks = np.pad(scores, (0, -len(scores) % b)).reshape(-1, b)
        suffix_needed = first % b != 0
        prefix_needed = ~suffix_needed | (first // b != (stop - 1) // b)
        with np.errstate(invalid="ignore"):
            prefix = np.nancumsum(blocks, axis=1, dtype=float).ravel()
            suffix = np.nancumsum(blocks[:, ::-1], axis=1, dtype=float)[:, ::-1].ravel()
            totals = np.where(prefix_needed, prefix[stop - 1], 0.)
            totals[suffix_needed] += suffix[first[suffix_needed]]

        valid = np.concatenate(([0], np.cumsum(~np.isnan(scores))))
        counts = valid[stop] - valid[first]
        mapped = np.zeros(length + self.padding_length)
        np.divide(totals, counts, out=mapped[:length], where=counts > 0)
        np.nan_to_num(mapped, copy=False)
        print(f"After reverse-windowing: scores.shape={mapped.shape}")
        return mapped

    def fit(self, X: np.ndarray, y=None, preprocess=True) -> 'KMeansAD':
        if preprocess:
            X = self._preprocess_data(X)
        self.model.fit(X)
        return self

    def predict(self, X: np.ndarray, preprocess=True) -> np.ndarray:
        if preprocess:
            X = self._preprocess_data(X)
        clusters = self.model.predict(X)
        diffs = np.linalg.norm(X - self.model.cluster_centers_[clusters], axis=1)
        return self._custom_reverse_windowing(diffs)

    def fit_predict(self, X, y=None) -> np.ndarray:
        X = self._preprocess_data(X)
        self.fit(X, y, preprocess=False)
        return self.predict(X, preprocess=False)
