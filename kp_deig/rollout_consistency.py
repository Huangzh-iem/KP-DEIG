"""Rollout-consistency losses and blind validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

from .dynamics import StructuralDynamicsBase
from .training import run_filter
from .filters import ExtendedRTS


@dataclass(frozen=True)
class SegmentSplit:
    train_mask: np.ndarray
    val_mask: np.ndarray
    train_blocks: list[int]
    val_blocks: list[int]
    block_edges: list[tuple[int, int]]


def make_blind_split(n_time: int, *, num_blocks: int = 10, val_blocks: Sequence[int] = (5, 10)) -> SegmentSplit:
    """Create a fixed block split without using true parameters or responses."""

    edges = np.linspace(0, int(n_time), int(num_blocks) + 1, dtype=int)
    val_zero = {int(v) - 1 for v in val_blocks}
    train_mask = np.zeros((n_time,), dtype=bool)
    val_mask = np.zeros((n_time,), dtype=bool)
    block_edges = []
    train_blocks = []
    val_block_list = []
    for i in range(int(num_blocks)):
        start, end = int(edges[i]), int(edges[i + 1])
        block_edges.append((start, end))
        if i in val_zero:
            val_mask[start:end] = True
            val_block_list.append(i + 1)
        else:
            train_mask[start:end] = True
            train_blocks.append(i + 1)
    return SegmentSplit(train_mask=train_mask, val_mask=val_mask, train_blocks=train_blocks, val_blocks=val_block_list, block_edges=block_edges)


def mask_to_ranges(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    ranges: list[tuple[int, int]] = []
    i = 0
    while i < mask.size:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < mask.size and mask[j]:
            j += 1
        ranges.append((i, j))
        i = j
    return ranges


@torch.no_grad()
def smoothed_state_for_rollout(identifier: torch.nn.Module, y: torch.Tensor, dt: float, sensor_idx: np.ndarray, config: Mapping[str, object]):
    dynamics, result = run_filter(identifier, y, dt, sensor_idx, config)
    smoother = ExtendedRTS(covariance_jitter=float(config.get("filter", {}).get("covariance_jitter", 1.0e-8)))
    x_smooth, _ = smoother.smooth(result)
    return dynamics, x_smooth.detach(), result


def _anchor_indices(mask: np.ndarray, horizon: int, *, max_anchors: int, stride: int = 1) -> np.ndarray:
    valid = []
    for start, end in mask_to_ranges(mask):
        last = max(start, end - int(horizon) - 1)
        if last <= start:
            continue
        valid.extend(range(start, last, max(1, int(stride))))
    if not valid:
        return np.asarray([], dtype=int)
    values = np.asarray(valid, dtype=int)
    if values.size <= max_anchors:
        return values
    take = np.linspace(0, values.size - 1, int(max_anchors), dtype=int)
    return values[take]


def rollout_loss_by_horizon(
    dynamics: StructuralDynamicsBase,
    identifier: torch.nn.Module,
    y: torch.Tensor,
    x_smooth_detached: torch.Tensor,
    dt: float,
    mask: np.ndarray,
    *,
    r_scale: float,
    noise_ratio: float,
    horizons: Sequence[int] = (10, 40, 100),
    weights: Sequence[float] = (0.2, 0.3, 0.5),
    max_anchors_per_horizon: int = 16,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Open-loop multi-step observed-output loss.

    The smoothed state and input are detached before this function is called.
    Gradients therefore pass only through candidate structural parameters during
    the dynamics rollout and observation recovery.
    """

    params = identifier.values()
    obs_rms = torch.sqrt(torch.mean(y * y, dim=0)).detach()
    r_diag = torch.clamp((float(r_scale) * float(noise_ratio) * obs_rms) ** 2, min=1.0e-8)
    terms = []
    parts: dict[str, float] = {}
    total_weight = 0.0
    for horizon, weight in zip(horizons, weights):
        anchors = _anchor_indices(mask, int(horizon), max_anchors=int(max_anchors_per_horizon), stride=max(1, int(horizon) // 4))
        horizon_terms = []
        for anchor in anchors:
            state = x_smooth_detached[int(anchor)].clone()
            for j in range(1, int(horizon) + 1):
                idx_prev = int(anchor + j - 1)
                idx = int(anchor + j)
                if idx >= y.shape[0]:
                    break
                state = state.clone()
                state[-1] = x_smooth_detached[idx_prev, -1]
                state = dynamics.discrete_transition(state, params, dt)
                state = state.clone()
                state[-1] = x_smooth_detached[idx, -1]
                pred = dynamics.observation_function(state, params)
                resid = y[idx] - pred
                horizon_terms.append(torch.mean((resid * torch.rsqrt(r_diag)) ** 2))
        if horizon_terms:
            value = torch.mean(torch.stack(horizon_terms))
        else:
            value = torch.zeros((), dtype=y.dtype, device=y.device)
        terms.append(float(weight) * value)
        total_weight += float(weight)
        parts[f"rollout_h{int(horizon)}"] = float(value.detach())
        parts[f"rollout_h{int(horizon)}_anchors"] = int(anchors.size)
    if not terms:
        zero = torch.zeros((), dtype=y.dtype, device=y.device)
        return zero, parts
    loss = torch.sum(torch.stack(terms)) / max(total_weight, 1.0e-12)
    parts["rollout_loss"] = float(loss.detach())
    return loss, parts


def observed_window_scores(y: torch.Tensor, *, window: int = 80) -> np.ndarray:
    arr = y.detach().cpu().numpy().astype(np.float64)
    energy = np.mean(arr * arr, axis=1)
    grad = np.zeros_like(energy)
    grad[1:] = np.mean(np.diff(arr, axis=0) ** 2, axis=1)
    kernel = np.ones((max(1, int(window)),), dtype=np.float64)
    score = np.convolve(energy + grad, kernel, mode="same")
    score = score - np.min(score)
    if np.max(score) > 0:
        score = score / np.max(score)
    return score


def sample_multiscale_windows(
    y: torch.Tensor,
    train_mask: np.ndarray,
    *,
    lengths: Sequence[int] = (80, 300, 800),
    seed: int,
    uniform_probability: float = 0.20,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    score = observed_window_scores(y, window=min(120, y.shape[0]))
    rows = []
    n = int(y.shape[0])
    for length in lengths:
        length = int(min(max(4, length), max(4, n // 2)))
        valid = []
        for start, end in mask_to_ranges(train_mask):
            if end - start > length + 2:
                valid.extend(range(start, end - length - 1))
        if not valid:
            valid = list(range(0, max(1, n - length - 1)))
        valid_arr = np.asarray(valid, dtype=int)
        if rng.random() < float(uniform_probability):
            probs = None
            mode = "uniform"
        else:
            weights = np.asarray([np.mean(score[s : min(n, s + length)]) for s in valid_arr], dtype=np.float64)
            weights = weights + 1.0e-6
            probs = weights / np.sum(weights)
            mode = "score"
        idx = int(rng.choice(np.arange(valid_arr.size), p=probs))
        start = int(valid_arr[idx])
        rows.append(
            {
                "length": int(length),
                "start": int(start),
                "end": int(min(n, start + length)),
                "score": float(np.mean(score[start : min(n, start + length)])),
                "sampling_mode": mode,
            }
        )
    return rows
