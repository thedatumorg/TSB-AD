"""
OptiStreamAI: day-ahead seasonal trend forecasting for silent data failures.

Adapted for TSB-AD from the open-source OptiStreamAI project
(https://github.com/AlexAI07/OptiStreamAI, Apache-2.0, file optistreamai/trend.py).

Method
------
OptiStreamAI was built to catch silent failures in event KPI feeds (for
example a drop in play counts caused by a broken tracking pipeline). It
learns the normal seasonal shape of a series from clean history and then
forecasts the series one season ahead ("day-ahead"). The forecast for a
season uses only data observed before that season started, so it does not
adapt to live values inside the season. This is what lets it keep flagging
gradual leaks and long level shifts that a one-step-ahead model absorbs.

1. Seasonal regression: y_t = c + sum_j [a_j sin(2 pi j t / P) + b_j cos(2 pi j t / P)] + e_t
   with k Fourier pairs and period P (estimated with TSB-AD's find_length_rank
   when not given). Optionally e_t follows an ARMA(1,1) process, as in the
   released OptiStreamAI v0.1.0. Here it is estimated in two stages
   (least squares regression, then ARMA on its residuals, last 10,000
   training points at most) instead of jointly with SARIMAX, so that series
   with hundreds of thousands of points run in seconds.
2. The model is fitted once on the training prefix (semi-supervised setting).
3. The test series is forecast in blocks of one period. Each block is
   forecast from data up to the end of the previous block, without refitting.
4. Score: absolute deviation from the forecast divided by a robust scale
   (median absolute deviation of the training residuals).
5. Persistence: the released method raises a flag only after `persist`
   consecutive breaches. The continuous analogue used here is a causal
   running minimum of the score over `persist` points, so isolated spikes
   are damped and sustained deviations keep a high score.

Differences from the product version (documented for transparency)
-------------------------------------------------------------------
* TSB-AD series are z-normalized and can be negative, so the log(1 + KPI)
  transform and the relative deviation |actual - expected| / expected are
  replaced by an additive model and a robust z-type score.
* There is no calendar in TSB-AD, so the weekend indicator and weekend
  Fourier terms of the product version are not used.
* The product version applies a fixed threshold (10 percent) and groups
  nearby flags into incidents. TSB-AD evaluates continuous scores with
  threshold-free measures, so neither step is applied here.
"""

from __future__ import annotations

import warnings

import numpy as np

from TSB_AD.models.base import BaseDetector
from TSB_AD.utils.slidingWindows import find_length_rank


def _fourier(idx: np.ndarray, period: int, k: int) -> np.ndarray:
    cols = []
    for j in range(1, k + 1):
        w = 2.0 * np.pi * j * idx / period
        cols.append(np.sin(w))
        cols.append(np.cos(w))
    return np.column_stack(cols) if cols else np.zeros((len(idx), 0))


def _causal_running_min(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    pad = np.concatenate([np.full(k - 1, np.inf), x])
    return np.lib.stride_tricks.sliding_window_view(pad, k).min(axis=1)


class OptiStreamAI(BaseDetector):
    def __init__(self, period=0, k=3, arma=False, persist=3, normalize=True, arma_window=10000):
        super().__init__()
        self.arma_window = int(arma_window)
        self.period = int(period)
        self.k = int(k)
        self.arma = bool(arma)
        self.persist = int(persist)
        self.normalize = normalize
        self.decision_scores_ = None

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float).reshape(len(X), -1)[:, 0]
        self.n_train_ = len(x)
        if self.normalize:
            self.mu_ = float(np.mean(x))
            self.sd_ = float(np.std(x)) or 1.0
        else:
            self.mu_, self.sd_ = 0.0, 1.0
        x = (x - self.mu_) / self.sd_

        P = self.period
        if P <= 1:
            P = int(find_length_rank(x.reshape(-1, 1), rank=1))
        P = int(max(2, min(P, max(2, len(x) // 2))))
        self.period_ = P
        k = int(max(0, min(self.k, P // 2)))
        self.k_ = k

        exog = _fourier(np.arange(len(x)), P, k)
        A = np.column_stack([np.ones(len(x)), exog])
        self.beta_, *_ = np.linalg.lstsq(A, x, rcond=None)
        resid = x - A @ self.beta_

        # Optional ARMA(1,1) on the regression errors. Two-stage estimate
        # (regression first, then ARMA on its residuals) so that long series
        # stay fast. The ARMA is fitted on at most the last `arma_window`
        # training points.
        self.phi_, self.theta_, self.c_ = 0.0, 0.0, 0.0
        self.has_arma_ = False
        if self.arma and len(x) > 50:
            try:
                from statsmodels.tsa.arima.model import ARIMA
                r = resid[-self.arma_window:]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = ARIMA(r, order=(1, 0, 1), trend="c").fit()
                par = dict(zip(fit.model.param_names, fit.params))
                self.phi_ = float(np.clip(par.get("ar.L1", 0.0), -0.999, 0.999))
                self.theta_ = float(np.clip(par.get("ma.L1", 0.0), -0.999, 0.999))
                self.c_ = float(par.get("const", 0.0))
                self.has_arma_ = True
            except Exception:
                self.has_arma_ = False

        fitted = A @ self.beta_ + self._arma_correction(resid, origins=None)
        res2 = x - fitted
        mad = np.median(np.abs(res2 - np.median(res2))) * 1.4826
        self.scale_ = float(mad) if mad > 1e-9 else (float(np.std(res2)) or 1.0)
        self.decision_scores_ = _causal_running_min(np.abs(res2) / self.scale_, self.persist)
        return self

    # ------------------------------------------------------------ ARMA part
    def _innovations(self, r):
        """One-step innovations of the ARMA(1,1) model for residual series r."""
        phi, th, mu = self.phi_, self.theta_, self.c_
        z = r - mu
        e = np.empty(len(z))
        prev_z, prev_e = 0.0, 0.0
        for t in range(len(z)):
            e[t] = z[t] - phi * prev_z - th * prev_e
            prev_z, prev_e = z[t], e[t]
        return e

    def _arma_correction(self, r, origins):
        """ARMA forecast of the regression residual r.

        origins=None gives one-step-ahead (in-sample) predictions. Otherwise
        `origins` is an array that, for every point, holds the index of the
        last point known when its forecast was made (the end of the previous
        season block). h-step forecast from origin o:
        mu + phi**(h-1) * (phi * z_o + theta * e_o).
        """
        n = len(r)
        if not self.has_arma_:
            return np.zeros(n)
        phi, th, mu = self.phi_, self.theta_, self.c_
        z = r - mu
        e = self._innovations(r)
        if origins is None:
            out = np.full(n, mu)
            out[1:] += phi * z[:-1] + th * e[:-1]
            return out
        out = np.full(n, mu)
        ok = origins >= 0
        o = origins[ok]
        h = np.arange(n)[ok] - o
        out[ok] += phi ** (h - 1) * (phi * z[o] + th * e[o])
        return out

    # ---------------------------------------------------------- scoring
    def decision_function(self, X):
        """Score a series that starts with the training data.

        TSB-AD passes the full series in the semi-supervised setting. The
        training part is scored with in-sample fitted values. The rest is
        forecast season-ahead: every point of a test season is predicted
        from data that ended when the previous season ended.
        """
        x = np.asarray(X, dtype=float).reshape(len(X), -1)[:, 0]
        x = (x - self.mu_) / self.sd_
        n, n_tr, P = len(x), self.n_train_, self.period_
        if n <= n_tr:
            return self.decision_scores_[:n].copy()
        A = np.column_stack([np.ones(n), _fourier(np.arange(n), P, self.k_)])
        base = A @ self.beta_
        r = x - base
        idx = np.arange(n)
        origins = np.full(n, -1)
        test = idx >= n_tr
        origins[test] = n_tr - 1 + ((idx[test] - n_tr) // P) * P
        fc = self._arma_correction(r, origins)
        insample = self._arma_correction(r, None)
        expected = base + np.where(test, fc, insample)
        dev = np.abs(x - expected) / self.scale_
        return _causal_running_min(dev, self.persist)
