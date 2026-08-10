"""Differentiable KF, EKF, and Extended RTS smoother."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .dynamics import LinearShearDynamics, StructuralDynamicsBase, symmetrize
from .robust import RobustConfig, correntropy_loss_from_whitened, robust_observation_covariance, whiten_innovation


@dataclass
class FilterResult:
    x_filt: torch.Tensor
    p_filt: torch.Tensor
    x_pred: torch.Tensor
    p_pred: torch.Tensor
    f_mats: torch.Tensor
    innovations: torch.Tensor
    s_mats: torch.Tensor
    y_pred: torch.Tensor
    weights: torch.Tensor | None = None
    sigmas: torch.Tensor | None = None


def _eye(n: int, ref: torch.Tensor) -> torch.Tensor:
    return torch.eye(n, dtype=ref.dtype, device=ref.device)


def stabilize_spd(mat: torch.Tensor, jitter: float) -> torch.Tensor:
    value = symmetrize(mat) + float(jitter) * _eye(mat.shape[0], mat)
    try:
        eigvals = torch.linalg.eigvalsh(value)
    except RuntimeError:
        return value
    min_eig = torch.min(eigvals).detach().item()
    if min_eig < float(jitter):
        value = value + (float(jitter) - float(min_eig)) * _eye(mat.shape[0], mat)
    return value


def cholesky_with_jitter(mat: torch.Tensor, jitter: float, max_tries: int = 8) -> torch.Tensor:
    eye = _eye(mat.shape[0], mat)
    value = symmetrize(mat)
    jitter_value = float(jitter)
    for _ in range(max_tries):
        try:
            return torch.linalg.cholesky(value + jitter_value * eye)
        except RuntimeError:
            jitter_value *= 10.0
    eigvals, eigvecs = torch.linalg.eigh(value)
    repaired = eigvecs @ torch.diag(torch.clamp(eigvals, min=jitter_value)) @ eigvecs.T
    return torch.linalg.cholesky(stabilize_spd(repaired, jitter_value))


def right_solve_spd(a_mat: torch.Tensor, spd: torch.Tensor, jitter: float) -> torch.Tensor:
    chol = cholesky_with_jitter(spd, jitter)
    return torch.cholesky_solve(a_mat.T, chol).T


def initial_state_and_cov(
    dynamics: StructuralDynamicsBase,
    *,
    q_ag_std: float = 0.30,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = dynamics.state_dim()
    dof = dynamics.dof
    x0 = torch.zeros((n,), dtype=dtype, device=device)
    if n == 2 * dof + 1:
        diag = torch.cat(
            [
                torch.full((dof,), 1.0e-8, dtype=dtype, device=device),
                torch.full((dof,), 1.0e-5, dtype=dtype, device=device),
                torch.tensor([float(q_ag_std) ** 2], dtype=dtype, device=device),
            ]
        )
    else:
        diag = torch.cat(
            [
                torch.full((dof,), 1.0e-8, dtype=dtype, device=device),
                torch.full((dof,), 1.0e-5, dtype=dtype, device=device),
                torch.full((dof,), 1.0e-6, dtype=dtype, device=device),
                torch.tensor([float(q_ag_std) ** 2], dtype=dtype, device=device),
            ]
        )
    return x0, torch.diag(diag)


def process_noise_matrix(
    dynamics: StructuralDynamicsBase,
    *,
    q_u: float,
    q_v: float,
    q_z: float,
    q_ag: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    dof = dynamics.dof
    if dynamics.state_dim() == 2 * dof + 1:
        diag = torch.cat(
            [
                torch.full((dof,), float(q_u), dtype=dtype, device=device),
                torch.full((dof,), float(q_v), dtype=dtype, device=device),
                torch.tensor([float(q_ag)], dtype=dtype, device=device),
            ]
        )
    else:
        diag = torch.cat(
            [
                torch.full((dof,), float(q_u), dtype=dtype, device=device),
                torch.full((dof,), float(q_v), dtype=dtype, device=device),
                torch.full((dof,), float(q_z), dtype=dtype, device=device),
                torch.tensor([float(q_ag)], dtype=dtype, device=device),
            ]
        )
    return torch.diag(diag)


def observation_noise_from_data(acc_obs: torch.Tensor, r_scale: float, noise_ratio: float = 0.02) -> torch.Tensor:
    obs_rms = torch.sqrt(torch.mean(acc_obs * acc_obs, dim=0)).detach()
    diag = torch.clamp((float(r_scale) * float(noise_ratio) * obs_rms) ** 2, min=1.0e-8)
    return torch.diag(diag)


class DifferentiableKF:
    """Standard linear Kalman filter with Joseph covariance update."""

    def __init__(self, covariance_jitter: float = 1.0e-8):
        self.covariance_jitter = float(covariance_jitter)

    def run(
        self,
        dynamics: LinearShearDynamics,
        params: Mapping[str, torch.Tensor],
        y: torch.Tensor,
        dt: float,
        *,
        x0: torch.Tensor | None = None,
        p0: torch.Tensor | None = None,
        q_mat: torch.Tensor | None = None,
        r_mat: torch.Tensor | None = None,
        robust_cfg: RobustConfig | None = None,
        detach_updates: bool = False,
        covariance_update: str = "joseph",
    ) -> FilterResult:
        if not isinstance(dynamics, LinearShearDynamics):
            raise TypeError("DifferentiableKF requires LinearShearDynamics.")
        robust_cfg = robust_cfg or RobustConfig()
        dtype, device = y.dtype, y.device
        n_state = dynamics.state_dim()
        n_obs = y.shape[1]
        if x0 is None or p0 is None:
            x0_default, p0_default = initial_state_and_cov(dynamics, dtype=dtype, device=device)
            x0 = x0_default if x0 is None else x0
            p0 = p0_default if p0 is None else p0
        if q_mat is None:
            q_mat = process_noise_matrix(dynamics, q_u=1.0e-11, q_v=1.0e-7, q_z=1.0e-8, q_ag=0.1, dtype=dtype, device=device)
        if r_mat is None:
            r_mat = observation_noise_from_data(y, 1.0)

        a_mat = dynamics.discrete_matrix(params, dt)
        h_mat = dynamics.observation_matrix(params)
        eye_n = _eye(n_state, y)

        x_filt = [x0]
        p_filt = [p0]
        x_pred = [x0]
        p_pred = [p0]
        f_mats = [a_mat]
        innovations = [torch.zeros((n_obs,), dtype=dtype, device=device)]
        s_mats = [stabilize_spd(r_mat, self.covariance_jitter)]
        y_preds = [h_mat @ x0]
        weight_hist: list[torch.Tensor] = []
        sigma_hist: list[torch.Tensor] = []

        mean = x0
        cov = p0
        for i in range(1, y.shape[0]):
            mean_pred = a_mat @ mean
            cov_pred = stabilize_spd(a_mat @ cov @ a_mat.T + q_mat, self.covariance_jitter)
            pred_y = h_mat @ mean_pred
            innov = y[i] - pred_y
            s_base = stabilize_spd(h_mat @ cov_pred @ h_mat.T + r_mat, self.covariance_jitter)
            r_used = r_mat
            weights = torch.ones((n_obs,), dtype=dtype, device=device)
            sigmas = torch.full((n_obs,), float("nan"), dtype=dtype, device=device)
            if robust_cfg.enabled and robust_cfg.mode == "robust_update":
                r_used, weights, sigmas = robust_observation_covariance(innov, s_base, r_mat, robust_cfg)
            s_mat = stabilize_spd(h_mat @ cov_pred @ h_mat.T + r_used, self.covariance_jitter)
            gain = right_solve_spd(cov_pred @ h_mat.T, s_mat, self.covariance_jitter)
            mean = mean_pred + gain @ innov
            if covariance_update == "simple":
                cov = stabilize_spd(cov_pred - gain @ s_mat @ gain.T, self.covariance_jitter)
            else:
                ikh = eye_n - gain @ h_mat
                cov = stabilize_spd(ikh @ cov_pred @ ikh.T + gain @ r_used @ gain.T, self.covariance_jitter)
            if detach_updates:
                mean = mean.detach()
                cov = cov.detach()

            x_pred.append(mean_pred)
            p_pred.append(cov_pred)
            x_filt.append(mean)
            p_filt.append(cov)
            f_mats.append(a_mat)
            innovations.append(innov)
            s_mats.append(s_mat)
            y_preds.append(pred_y)
            weight_hist.append(weights)
            sigma_hist.append(sigmas)

        weights_tensor = None
        sigmas_tensor = None
        if weight_hist:
            weights_tensor = torch.vstack([torch.ones((n_obs,), dtype=dtype, device=device), *weight_hist])
            sigmas_tensor = torch.vstack([torch.full((n_obs,), float("nan"), dtype=dtype, device=device), *sigma_hist])
        return FilterResult(
            x_filt=torch.stack(x_filt),
            p_filt=torch.stack(p_filt),
            x_pred=torch.stack(x_pred),
            p_pred=torch.stack(p_pred),
            f_mats=torch.stack(f_mats),
            innovations=torch.stack(innovations),
            s_mats=torch.stack(s_mats),
            y_pred=torch.stack(y_preds),
            weights=weights_tensor,
            sigmas=sigmas_tensor,
        )


class DifferentiableEKF:
    """Extended Kalman filter using autograd Jacobians."""

    def __init__(self, covariance_jitter: float = 1.0e-8, jacobian_backend: str = "torch_func"):
        self.covariance_jitter = float(covariance_jitter)
        self.jacobian_backend = jacobian_backend

    def _jacobian(self, func, x: torch.Tensor) -> torch.Tensor:
        if self.jacobian_backend == "torch_func" and hasattr(torch, "func"):
            return torch.func.jacrev(func)(x)
        x_req = x.detach().clone().requires_grad_(True)
        return torch.autograd.functional.jacobian(func, x_req, create_graph=True)

    def run(
        self,
        dynamics: StructuralDynamicsBase,
        params: Mapping[str, torch.Tensor],
        y: torch.Tensor,
        dt: float,
        *,
        x0: torch.Tensor | None = None,
        p0: torch.Tensor | None = None,
        q_mat: torch.Tensor | None = None,
        r_mat: torch.Tensor | None = None,
        robust_cfg: RobustConfig | None = None,
        detach_updates: bool = False,
        covariance_update: str = "joseph",
    ) -> FilterResult:
        robust_cfg = robust_cfg or RobustConfig()
        dtype, device = y.dtype, y.device
        n_state = dynamics.state_dim()
        n_obs = y.shape[1]
        if x0 is None or p0 is None:
            x0_default, p0_default = initial_state_and_cov(dynamics, dtype=dtype, device=device)
            x0 = x0_default if x0 is None else x0
            p0 = p0_default if p0 is None else p0
        if q_mat is None:
            q_mat = process_noise_matrix(dynamics, q_u=1.0e-11, q_v=1.0e-7, q_z=1.0e-8, q_ag=0.1, dtype=dtype, device=device)
        if r_mat is None:
            r_mat = observation_noise_from_data(y, 1.0)

        eye_n = _eye(n_state, y)
        x_filt = [x0]
        p_filt = [p0]
        x_pred = [x0]
        p_pred = [p0]
        f_mats = [_eye(n_state, y)]
        innovations = [torch.zeros((n_obs,), dtype=dtype, device=device)]
        s_mats = [stabilize_spd(r_mat, self.covariance_jitter)]
        y_preds = [dynamics.observation_function(x0, params)]
        weight_hist: list[torch.Tensor] = []
        sigma_hist: list[torch.Tensor] = []

        mean = x0
        cov = p0
        for i in range(1, y.shape[0]):
            trans = lambda state: dynamics.discrete_transition(state, params, dt)
            f_jac = self._jacobian(trans, mean)
            mean_pred = trans(mean)
            cov_pred = stabilize_spd(f_jac @ cov @ f_jac.T + q_mat, self.covariance_jitter)

            obs_fn = lambda state: dynamics.observation_function(state, params)
            h_jac = self._jacobian(obs_fn, mean_pred)
            pred_y = obs_fn(mean_pred)
            innov = y[i] - pred_y
            s_base = stabilize_spd(h_jac @ cov_pred @ h_jac.T + r_mat, self.covariance_jitter)
            r_used = r_mat
            weights = torch.ones((n_obs,), dtype=dtype, device=device)
            sigmas = torch.full((n_obs,), float("nan"), dtype=dtype, device=device)
            if robust_cfg.enabled and robust_cfg.mode == "robust_update":
                r_used, weights, sigmas = robust_observation_covariance(innov, s_base, r_mat, robust_cfg)
            s_mat = stabilize_spd(h_jac @ cov_pred @ h_jac.T + r_used, self.covariance_jitter)
            gain = right_solve_spd(cov_pred @ h_jac.T, s_mat, self.covariance_jitter)
            mean = mean_pred + gain @ innov
            if covariance_update == "simple":
                cov = stabilize_spd(cov_pred - gain @ s_mat @ gain.T, self.covariance_jitter)
            else:
                ikh = eye_n - gain @ h_jac
                cov = stabilize_spd(ikh @ cov_pred @ ikh.T + gain @ r_used @ gain.T, self.covariance_jitter)
            if detach_updates:
                mean = mean.detach()
                cov = cov.detach()

            x_pred.append(mean_pred)
            p_pred.append(cov_pred)
            x_filt.append(mean)
            p_filt.append(cov)
            f_mats.append(f_jac)
            innovations.append(innov)
            s_mats.append(s_mat)
            y_preds.append(pred_y)
            weight_hist.append(weights)
            sigma_hist.append(sigmas)

        weights_tensor = None
        sigmas_tensor = None
        if weight_hist:
            weights_tensor = torch.vstack([torch.ones((n_obs,), dtype=dtype, device=device), *weight_hist])
            sigmas_tensor = torch.vstack([torch.full((n_obs,), float("nan"), dtype=dtype, device=device), *sigma_hist])
        return FilterResult(
            x_filt=torch.stack(x_filt),
            p_filt=torch.stack(p_filt),
            x_pred=torch.stack(x_pred),
            p_pred=torch.stack(p_pred),
            f_mats=torch.stack(f_mats),
            innovations=torch.stack(innovations),
            s_mats=torch.stack(s_mats),
            y_pred=torch.stack(y_preds),
            weights=weights_tensor,
            sigmas=sigmas_tensor,
        )


class ExtendedRTS:
    """RTS smoother for linear KF and EKF forward passes."""

    def __init__(self, covariance_jitter: float = 1.0e-8):
        self.covariance_jitter = float(covariance_jitter)

    def smooth(self, result: FilterResult) -> tuple[torch.Tensor, torch.Tensor]:
        x_smooth = [item for item in result.x_filt]
        p_smooth = [item for item in result.p_filt]
        for k in range(result.x_filt.shape[0] - 2, -1, -1):
            f_next = result.f_mats[k + 1]
            gain = right_solve_spd(result.p_filt[k] @ f_next.T, result.p_pred[k + 1], self.covariance_jitter)
            x_smooth[k] = result.x_filt[k] + gain @ (x_smooth[k + 1] - result.x_pred[k + 1])
            p_smooth[k] = stabilize_spd(
                result.p_filt[k] + gain @ (p_smooth[k + 1] - result.p_pred[k + 1]) @ gain.T,
                self.covariance_jitter,
            )
        return torch.stack(x_smooth), torch.stack(p_smooth)


def innovation_loss(
    result: FilterResult,
    *,
    mode: str = "nis",
    robust_cfg: RobustConfig | None = None,
    start: int = 1,
) -> tuple[torch.Tensor, dict[str, float]]:
    robust_cfg = robust_cfg or RobustConfig()
    terms = []
    weights_low = []
    for i in range(int(start), result.innovations.shape[0]):
        nu = result.innovations[i]
        s_mat = result.s_mats[i]
        if mode == "mse":
            terms.append(torch.mean(nu * nu))
        else:
            e_white = whiten_innovation(nu, s_mat)
            if mode == "correntropy" or (robust_cfg.enabled and robust_cfg.mode == "weighted_innovation"):
                value, weights, _ = correntropy_loss_from_whitened(e_white, robust_cfg)
                terms.append(value / max(1, e_white.numel()))
                weights_low.append(torch.mean((weights < 0.5).to(e_white.dtype)))
            elif mode == "nis":
                terms.append(torch.sum(e_white * e_white) / max(1, e_white.numel()))
            else:
                raise ValueError(f"Unsupported innovation loss: {mode}")
    if not terms:
        zero = torch.zeros((), dtype=result.innovations.dtype, device=result.innovations.device)
        return zero, {"innovation_loss": 0.0}
    loss = torch.mean(torch.stack(terms))
    parts = {"innovation_loss": float(loss.detach())}
    if weights_low:
        parts["weights_below_0p5_percent"] = float(100.0 * torch.mean(torch.stack(weights_low)).detach())
    return loss, parts
