"""Condition on context channels, then score the raw and residual views."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from .representation import adjusted, encode


def _ridge_residuals(context, target):
    if context.shape[1] == 0 or len(target) < 128:
        return target - target.mean(axis=0)

    indices = np.arange(len(target))
    width = int(np.clip(len(target) // 18, 32, 1024))
    gap = max(4, width // 16)
    residual = np.empty_like(target)
    for fold in range(3):
        hold = (indices // width) % 3 == fold
        exclude = hold | (((indices - gap) // width) % 3 == fold)
        exclude |= ((indices + gap) // width) % 3 == fold
        train = indices[~exclude]
        if len(train) > 8192:
            train = train[np.linspace(0, len(train) - 1, 8192, dtype=int)]
        train_context, train_target = context[train], target[train]
        center, scale = train_target.mean(axis=0), train_target.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        targets = np.clip((train_target - center) / scale, -5.0, 5.0)
        mean, std = train_context.mean(axis=0), train_context.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        features = (train_context - mean) / std
        penalty = len(train) * 0.05 * np.eye(context.shape[1])
        coef = np.linalg.solve(features.T @ features + penalty, features.T @ targets)
        pred = np.clip(((context[hold] - mean) / std) @ coef, -5.0, 5.0)
        residual[hold] = target[hold] - (center + scale * pred)
    return residual


@torch.inference_mode()
def _event_probabilities(net, features):
    # The halo exceeds the receptive field and is aligned with the pooling grid.
    tensor = torch.from_numpy(features)
    scores = []
    for start in range(0, len(tensor), 16384):
        first = max(0, start - 1024)
        last = min(len(tensor), start + 16384 + 1024)
        logits = net(tensor[None, first:last])
        offset = start - first
        scores.append(logits.softmax(1)[0, 1:, offset:offset + 16384].numpy().copy())
    return np.concatenate(scores, axis=1)


def _readout(net, features, n_channels):
    width_scale = 1.0 / np.sqrt(min(n_channels, 16))
    magnitude = features[:, 0].astype(np.float64)
    evidence = features[:, 3].astype(np.float64) + 0.25 * magnitude
    evidence += width_scale * features[:, 9].astype(np.float64)
    if n_channels == 1:
        pair = np.zeros_like(evidence)
    else:
        rms = features[:, 2].astype(np.float64)
        pair = np.sqrt(np.maximum((n_channels * magnitude**2 - rms**2) / (n_channels - 1), 0.0))

    short, long = _event_probabilities(net, features)
    fast = evidence * (1.0 + short)
    slow = (pair + 0.5 * evidence) * long
    fast = sum(gaussian_filter1d(fast, sigma=w * width_scale) for w in (16, 32, 64)) / 3.0
    slow = gaussian_filter1d(slow, sigma=64.0)
    interval = np.log1p(fast + slow).astype(np.float32)
    level = np.log1p(features[:, 3])
    neighbors = np.pad(level, 1, mode="edge")
    point = np.maximum(0.0, level - np.maximum(neighbors[:-2], neighbors[2:]))
    return interval, point


def score_series(net, data, condition, measurement):
    if len(data) == 0:
        return np.empty(0, dtype=np.float32)
    active = np.ptp(data, axis=0) > 0.0
    condition = [index for index in condition if active[index]]
    measurement = [index for index in measurement if active[index]]
    if not measurement:
        return np.zeros(len(data), dtype=np.float32)

    target = data[:, measurement]
    raw = target - target.mean(axis=0)
    errors = _ridge_residuals(data[:, condition], target)
    residual, weight = adjusted(raw, errors)
    n_channels = len(measurement)
    interval_raw, point_raw = _readout(net, encode(raw, raw, np.zeros(n_channels)), n_channels)
    if not np.any(weight):
        return interval_raw + 0.5 * point_raw
    interval_cond, point_cond = _readout(net, encode(raw, residual, weight), n_channels)
    interval = interval_raw + 0.5 * np.maximum(0.0, interval_cond - interval_raw)
    point = point_raw + 0.5 * np.maximum(0.0, point_cond - point_raw)
    return interval + 0.5 * point
