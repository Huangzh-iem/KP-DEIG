"""Validation diagnostics for KF/EKF nonlinear inversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from .dynamics import BoucWenShearDynamics, incidence_matrix_torch
from .filters import (
    FilterResult,
    ExtendedRTS,
    cholesky_with_jitter,
    initial_state_and_cov,
    right_solve_spd,
    stabilize_spd,
)
from .metrics import corr_score, r2_score, rmse
from .robust import whiten_innovation


def nis_values(result: FilterResult) -> tuple[np.ndarray, np.ndarray]:
    values = []
    normalized = []
    for i in range(1, result.innovations.shape[0]):
        e = whiten_innovation(result.innovations[i], result.s_mats[i])
        nis = torch.sum(e * e)
        values.append(float(nis.detach()))
        normalized.append(float((nis / max(1, e.numel())).detach()))
    return np.asarray(values, dtype=np.float64), np.asarray(normalized, dtype=np.float64)


def lag1_autocorr(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size < 3 or np.std(x) <= 1.0e-12:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def innovation_autocorrelation(result: FilterResult) -> float:
    return lag1_autocorr(result.innovations[1:].detach().cpu().numpy())


def covariance_min_eigs(result: FilterResult) -> tuple[float, float]:
    p_eigs = torch.linalg.eigvalsh(result.p_filt).detach().cpu().numpy()
    s_eigs = torch.linalg.eigvalsh(result.s_mats).detach().cpu().numpy()
    return float(np.min(p_eigs)), float(np.min(s_eigs))


def nis_diagnostics(result: FilterResult) -> dict[str, float]:
    nis, normalized = nis_values(result)
    p_min, s_min = covariance_min_eigs(result)
    innov = result.innovations[1:].detach().cpu().numpy()
    return {
        "mean_nis": float(np.mean(nis)) if nis.size else float("nan"),
        "median_nis": float(np.median(nis)) if nis.size else float("nan"),
        "mean_normalized_nis": float(np.mean(normalized)) if normalized.size else float("nan"),
        "nis_q05": float(np.quantile(nis, 0.05)) if nis.size else float("nan"),
        "nis_q95": float(np.quantile(nis, 0.95)) if nis.size else float("nan"),
        "innovation_mean": float(np.mean(innov)) if innov.size else float("nan"),
        "innovation_std": float(np.std(innov)) if innov.size else float("nan"),
        "innovation_lag1_autocorr": innovation_autocorrelation(result),
        "p_min_eig": p_min,
        "s_min_eig": s_min,
    }


def absolute_acceleration_consistency(
    data: dict[str, np.ndarray],
    dynamics: BoucWenShearDynamics,
    params: Mapping[str, torch.Tensor],
) -> dict[str, np.ndarray | float]:
    dtype = next(iter(params.values())).dtype
    states = []
    for u, v, z, ag in zip(data["disp"], data["vel"], data["z"], data["input"]):
        states.append(np.concatenate([u, v, z, [ag]]))
    x = torch.as_tensor(np.asarray(states), dtype=dtype)
    recovered = torch.stack([dynamics.recover_absolute_acceleration(xi, params) for xi in x]).detach().cpu().numpy()
    observed = torch.stack([dynamics.observation_function(xi, params) for xi in x]).detach().cpu().numpy()
    true_abs = np.asarray(data["abs_acc"], dtype=np.float64)
    dt = float(np.median(np.diff(data["time"])))
    fd_rel = np.gradient(data["vel"], dt, axis=0)
    fd_abs = fd_rel + data["input"][:, None]
    return {
        "true_abs_acc": true_abs,
        "recover_abs_acc": recovered,
        "observation_abs_acc": observed,
        "finite_difference_abs_acc": fd_abs,
        "recover_vs_true_max_abs": float(np.max(np.abs(recovered - true_abs))),
        "observation_vs_sensor_true_max_abs": float(
            np.max(np.abs(observed - true_abs[:, dynamics.sensor_idx.detach().cpu().numpy()]))
        ),
        "finite_difference_vs_true_rmse": rmse(true_abs, fd_abs),
        "recover_vs_true_r2": r2_score(true_abs, recovered),
    }


@dataclass
class KnownInputResult:
    filtered: FilterResult
    smoothed_state: torch.Tensor
    recovered: dict[str, np.ndarray]


def _known_input_rhs(x: torch.Tensor, ag: torch.Tensor, dynamics: BoucWenShearDynamics, params: Mapping[str, torch.Tensor]) -> torch.Tensor:
    full = torch.cat([x, ag.reshape(1)])
    deriv_full = dynamics.continuous_dynamics(full, params)
    return deriv_full[:-1]


def _known_input_transition(
    x: torch.Tensor,
    ag: torch.Tensor,
    dynamics: BoucWenShearDynamics,
    params: Mapping[str, torch.Tensor],
    dt: float,
) -> torch.Tensor:
    h = torch.as_tensor(float(dt), dtype=x.dtype, device=x.device)
    k1 = _known_input_rhs(x, ag, dynamics, params)
    k2 = _known_input_rhs(x + 0.5 * h * k1, ag, dynamics, params)
    k3 = _known_input_rhs(x + 0.5 * h * k2, ag, dynamics, params)
    k4 = _known_input_rhs(x + h * k3, ag, dynamics, params)
    return x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def _known_input_observation(x: torch.Tensor, ag: torch.Tensor, dynamics: BoucWenShearDynamics, params: Mapping[str, torch.Tensor]) -> torch.Tensor:
    full = torch.cat([x, ag.reshape(1)])
    return dynamics.observation_function(full, params)


def run_known_input_ekf(
    data: dict[str, np.ndarray],
    noisy_obs: dict[str, np.ndarray],
    dynamics: BoucWenShearDynamics,
    params: Mapping[str, torch.Tensor],
    *,
    q_u: float,
    q_v: float,
    q_z: float,
    r_scale: float,
    noise_ratio: float,
    jitter: float = 1.0e-8,
) -> KnownInputResult:
    y = torch.as_tensor(noisy_obs["abs_acc"], dtype=next(iter(params.values())).dtype)
    ag = torch.as_tensor(data["input"], dtype=y.dtype)
    n = 3 * dynamics.dof
    x0_full, p0_full = initial_state_and_cov(dynamics, dtype=y.dtype, device=y.device)
    mean = x0_full[:-1]
    cov = p0_full[:-1, :-1]
    q_diag = torch.cat(
        [
            torch.full((dynamics.dof,), float(q_u), dtype=y.dtype),
            torch.full((dynamics.dof,), float(q_v), dtype=y.dtype),
            torch.full((dynamics.dof,), float(q_z), dtype=y.dtype),
        ]
    )
    q_mat = torch.diag(q_diag)
    obs_rms = torch.sqrt(torch.mean(y * y, dim=0)).detach()
    r_mat = torch.diag(torch.clamp((float(r_scale) * float(noise_ratio) * obs_rms) ** 2, min=1.0e-8))
    eye = torch.eye(n, dtype=y.dtype)

    x_filt = [mean]
    p_filt = [cov]
    x_pred = [mean]
    p_pred = [cov]
    f_mats = [eye]
    innovations = [torch.zeros((y.shape[1],), dtype=y.dtype)]
    s_mats = [stabilize_spd(r_mat, jitter)]
    y_pred = [_known_input_observation(mean, ag[0], dynamics, params)]
    for i in range(1, y.shape[0]):
        trans = lambda state: _known_input_transition(state, ag[i - 1], dynamics, params, float(data["time"][i] - data["time"][i - 1]))
        f_jac = torch.func.jacrev(trans)(mean) if hasattr(torch, "func") else torch.autograd.functional.jacobian(trans, mean)
        mean_pred = trans(mean)
        cov_pred = stabilize_spd(f_jac @ cov @ f_jac.T + q_mat, jitter)
        obs_fn = lambda state: _known_input_observation(state, ag[i], dynamics, params)
        h_jac = torch.func.jacrev(obs_fn)(mean_pred) if hasattr(torch, "func") else torch.autograd.functional.jacobian(obs_fn, mean_pred)
        pred_y = obs_fn(mean_pred)
        innov = y[i] - pred_y
        s_mat = stabilize_spd(h_jac @ cov_pred @ h_jac.T + r_mat, jitter)
        gain = right_solve_spd(cov_pred @ h_jac.T, s_mat, jitter)
        mean = mean_pred + gain @ innov
        ikh = eye - gain @ h_jac
        cov = stabilize_spd(ikh @ cov_pred @ ikh.T + gain @ r_mat @ gain.T, jitter)
        x_pred.append(mean_pred)
        p_pred.append(cov_pred)
        x_filt.append(mean)
        p_filt.append(cov)
        f_mats.append(f_jac)
        innovations.append(innov)
        s_mats.append(s_mat)
        y_pred.append(pred_y)
    filt = FilterResult(
        x_filt=torch.stack(x_filt),
        p_filt=torch.stack(p_filt),
        x_pred=torch.stack(x_pred),
        p_pred=torch.stack(p_pred),
        f_mats=torch.stack(f_mats),
        innovations=torch.stack(innovations),
        s_mats=torch.stack(s_mats),
        y_pred=torch.stack(y_pred),
    )
    xs, _ = ExtendedRTS(jitter).smooth(filt)
    full_states = torch.cat([xs, ag.reshape(-1, 1)], dim=1)
    abs_acc = torch.stack([dynamics.recover_absolute_acceleration(xi, params) for xi in full_states])
    story_force = torch.stack([dynamics.recover_internal_force(xi, params) for xi in full_states])
    recovered = {
        "disp": xs[:, : dynamics.dof].detach().cpu().numpy(),
        "vel": xs[:, dynamics.dof : 2 * dynamics.dof].detach().cpu().numpy(),
        "z": xs[:, 2 * dynamics.dof : 3 * dynamics.dof].detach().cpu().numpy(),
        "abs_acc": abs_acc.detach().cpu().numpy(),
        "story_force": story_force.detach().cpu().numpy(),
        "input": data["input"].copy(),
    }
    return KnownInputResult(filtered=filt, smoothed_state=xs, recovered=recovered)
