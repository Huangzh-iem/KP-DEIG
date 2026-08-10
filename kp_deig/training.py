"""Training helpers for windowed KF/EKF warm-up and L-BFGS refinement."""

from __future__ import annotations

import copy
import math
from typing import Mapping

import numpy as np
import torch

from .dynamics import BoucWenShearDynamics, LinearShearDynamics, StructuralDynamicsBase, make_dynamics
from .filters import (
    DifferentiableEKF,
    DifferentiableKF,
    ExtendedRTS,
    FilterResult,
    innovation_loss,
    observation_noise_from_data,
    process_noise_matrix,
)
from .parameters import current_parameter_numpy, make_direct_from_identifier, structural_prior_loss
from .posterior_input_refinement import refine_unknown_input
from .robust import RobustConfig


def tensor_observations(
    noisy_obs: Mapping[str, np.ndarray],
    dtype: torch.dtype = torch.float32,
    config: Mapping[str, object] | None = None,
) -> torch.Tensor:
    data_cfg = config.get("data", {}) if isinstance(config, Mapping) else {}
    obs_type = str(data_cfg.get("observation_type", "abs_acc"))
    key = "disp" if obs_type in {"disp", "displacement"} else "abs_acc"
    return torch.as_tensor(noisy_obs[key], dtype=dtype)


def build_dynamics(config: Mapping[str, object], sensor_idx: np.ndarray) -> StructuralDynamicsBase:
    dof = int(config.get("data", {}).get("dof", 10))
    sensors = torch.as_tensor(sensor_idx, dtype=torch.long)
    return make_dynamics(config, dof=dof, sensor_idx=sensors)


def make_q_r(
    dynamics: StructuralDynamicsBase,
    y: torch.Tensor,
    config: Mapping[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    filter_cfg = config.get("filter", {})
    q_mat = process_noise_matrix(
        dynamics,
        q_u=float(filter_cfg.get("q_u", 1.0e-11)),
        q_v=float(filter_cfg.get("q_v", 1.0e-7)),
        q_z=float(filter_cfg.get("q_z", 1.0e-7)),
        q_ag=float(filter_cfg.get("q_ag", 0.1)),
        dtype=y.dtype,
        device=y.device,
    )
    noise_level = float(config.get("data", {}).get("noise", {}).get("level", 0.02))
    r_mat = observation_noise_from_data(y, float(filter_cfg.get("r_scale", 2.0)), noise_ratio=noise_level)
    return q_mat, r_mat


def select_filter(dynamics: StructuralDynamicsBase, config: Mapping[str, object]):
    filter_cfg = config.get("filter", {})
    filter_type = str(filter_cfg.get("type", "auto"))
    jitter = float(filter_cfg.get("covariance_jitter", 1.0e-8))
    if filter_type == "auto":
        filter_type = "kf" if isinstance(dynamics, LinearShearDynamics) else "ekf"
    if filter_type == "kf":
        return DifferentiableKF(covariance_jitter=jitter)
    if filter_type == "ekf":
        return DifferentiableEKF(
            covariance_jitter=jitter,
            jacobian_backend=str(filter_cfg.get("jacobian_backend", "torch_func")),
        )
    raise ValueError(f"Unsupported filter.type: {filter_type}")


def run_filter(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, object],
    *,
    x0: torch.Tensor | None = None,
    p0: torch.Tensor | None = None,
) -> tuple[StructuralDynamicsBase, FilterResult]:
    dynamics = build_dynamics(config, sensor_idx)
    params = identifier.values()
    q_mat, r_mat = make_q_r(dynamics, y, config)
    robust_cfg = RobustConfig.from_mapping(config.get("robust_filter", {}))
    filt = select_filter(dynamics, config)
    train_cfg = config.get("training", {})
    detach_updates = bool(train_cfg.get("detach_filter_updates", False))
    covariance_update = str(train_cfg.get("covariance_update", "joseph"))
    return dynamics, filt.run(
        dynamics,
        params,
        y,
        dt,
        x0=x0,
        p0=p0,
        q_mat=q_mat,
        r_mat=r_mat,
        robust_cfg=robust_cfg,
        detach_updates=detach_updates,
        covariance_update=covariance_update,
    )


def projected_dynamics_residual_loss(
    dynamics: StructuralDynamicsBase,
    params: Mapping[str, torch.Tensor],
    result: FilterResult,
    dt: float,
    config: Mapping[str, object],
) -> tuple[torch.Tensor, dict[str, float]]:
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    weight = float(train_cfg.get("projected_dynamics_weight", 0.0))
    zero = torch.zeros((), dtype=result.x_filt.dtype, device=result.x_filt.device)
    if weight <= 0.0:
        return zero, {"projected_dynamics_loss": 0.0}
    if not isinstance(dynamics, LinearShearDynamics):
        return zero, {"projected_dynamics_loss": 0.0}
    source = str(train_cfg.get("projection_state_source", "filtered"))
    x_hist = result.x_pred if source == "predicted" else result.x_filt
    if x_hist.shape[0] < 3:
        return zero, {"projected_dynamics_loss": 0.0}

    dof = dynamics.dof
    u = x_hist[:, :dof]
    v = x_hist[:, dof : 2 * dof]
    h = torch.as_tensor(float(dt), dtype=x_hist.dtype, device=x_hist.device)
    acc = (v[2:] - v[:-2]) / (2.0 * h)
    u_mid = u[1:-1]
    v_mid = v[1:-1]

    mass, damping, stiffness, _ = dynamics._mck(params)
    residual = acc @ mass.T + v_mid @ damping.T + u_mid @ stiffness.T
    influence = mass @ torch.ones((dof, 1), dtype=x_hist.dtype, device=x_hist.device)
    denom = torch.sum(influence * influence).clamp(min=1.0e-12)
    coeff = residual @ influence / denom
    projected = residual - coeff @ influence.T

    mode = str(train_cfg.get("projection_normalization", "force_rms"))
    if mode == "none":
        scale = torch.ones((), dtype=x_hist.dtype, device=x_hist.device)
    elif mode == "inertia_rms":
        scale = torch.sqrt(torch.mean((acc @ mass.T).detach() ** 2)).clamp(min=1.0e-8)
    else:
        force = v_mid @ damping.T + u_mid @ stiffness.T
        scale = torch.sqrt(torch.mean(force.detach() ** 2)).clamp(min=1.0e-8)
    loss = torch.mean((projected / scale) ** 2)
    return loss, {"projected_dynamics_loss": float(loss.detach())}


def input_smoothness_loss(result: FilterResult, config: Mapping[str, object], *, start: int = 1) -> tuple[torch.Tensor, dict[str, float]]:
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    weight = float(train_cfg.get("input_smooth_weight", 0.0))
    x_hist = result.x_filt
    if weight <= 0.0 or x_hist.shape[0] < 3:
        zero = torch.zeros((), dtype=x_hist.dtype, device=x_hist.device)
        return zero, {"input_smooth_loss": 0.0}
    input_hist = x_hist[:, -1]
    begin = max(1, int(start))
    if begin >= input_hist.shape[0]:
        begin = 1
    diff = input_hist[begin:] - input_hist[begin - 1 : -1]
    if diff.numel() == 0:
        zero = torch.zeros((), dtype=x_hist.dtype, device=x_hist.device)
        return zero, {"input_smooth_loss": 0.0}
    scale_mode = str(train_cfg.get("input_smooth_scale", "rms"))
    if scale_mode == "unit":
        scale = torch.ones((), dtype=x_hist.dtype, device=x_hist.device)
    else:
        scale = torch.sqrt(torch.mean(input_hist.detach() ** 2)).clamp(min=1.0e-6)
    loss = torch.mean((diff / scale) ** 2)
    return loss, {"input_smooth_loss": float(loss.detach())}


def filter_loss(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, object],
    *,
    x0: torch.Tensor | None = None,
    p0: torch.Tensor | None = None,
    start: int = 1,
) -> tuple[torch.Tensor, dict[str, float], FilterResult]:
    dynamics, result = run_filter(identifier, y, dt, sensor_idx, config, x0=x0, p0=p0)
    train_cfg = config.get("training", {})
    robust_cfg = RobustConfig.from_mapping(config.get("robust_filter", {}))
    loss_mode = str(train_cfg.get("innovation_loss", "nis"))
    if loss_mode == "legacy_mse":
        acc_scale = torch.clamp(torch.max(torch.abs(y)).detach(), min=1.0e-2)
        innov = result.innovations[int(start) :]
        if innov.numel() == 0:
            loss_innov = torch.zeros((), dtype=y.dtype, device=y.device)
        else:
            loss_innov = torch.mean((innov / acc_scale) ** 2)
        parts = {"innovation_loss": float(loss_innov.detach())}
    else:
        loss_innov, parts = innovation_loss(
            result,
            mode=loss_mode,
            robust_cfg=robust_cfg,
            start=start,
        )
    prior = structural_prior_loss(identifier, config)
    prior_weight = float(train_cfg.get("prior_weight", 0.05))
    projection_loss, projection_parts = projected_dynamics_residual_loss(dynamics, identifier.values(), result, dt, config)
    projection_weight = float(train_cfg.get("projected_dynamics_weight", 0.0))
    smooth_loss, smooth_parts = input_smoothness_loss(result, config, start=start)
    smooth_weight = float(train_cfg.get("input_smooth_weight", 0.0))
    loss = loss_innov + prior_weight * prior + projection_weight * projection_loss + smooth_weight * smooth_loss
    parts["prior_loss"] = float(prior.detach())
    parts.update(projection_parts)
    parts.update(smooth_parts)
    return loss, parts, result


@torch.no_grad()
def refresh_filter_cache(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    _, result = run_filter(identifier, y, dt, sensor_idx, config)
    return result.x_filt.detach(), result.p_filt.detach()


def windowed_innovation_loss(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    starts: np.ndarray,
    cache_x: torch.Tensor,
    cache_p: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, object],
) -> tuple[torch.Tensor, dict[str, float]]:
    train_cfg = config.get("training", {})
    window_length = int(train_cfg.get("window_length", 80))
    burn_in = int(train_cfg.get("burn_in", 20))
    terms = []
    part_rows = []
    for start in starts:
        start_i = int(start)
        end_i = min(start_i + window_length, y.shape[0])
        if end_i - start_i < 3:
            continue
        y_window = y[start_i:end_i]
        x0 = cache_x[start_i].detach()
        p0 = cache_p[start_i].detach()
        start_loss = max(1, min(burn_in + 1, y_window.shape[0] - 1))
        loss, parts, _ = filter_loss(identifier, y_window, dt, sensor_idx, config, x0=x0, p0=p0, start=start_loss)
        terms.append(loss)
        part_rows.append(parts)
    if not terms:
        zero = torch.zeros((), dtype=y.dtype, device=y.device)
        return zero, {"innovation_loss": 0.0, "prior_loss": 0.0, "num_windows": 0}
    loss = torch.mean(torch.stack(terms))
    merged: dict[str, float] = {"num_windows": int(len(terms))}
    for key in part_rows[0]:
        merged[key] = float(np.mean([row.get(key, math.nan) for row in part_rows]))
    return loss, merged


def sample_window_starts(
    y: torch.Tensor,
    window_length: int,
    count: int,
    rng: np.random.Generator,
    config: Mapping[str, object],
) -> np.ndarray:
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    max_start = max(1, int(y.shape[0]) - int(window_length))
    count = max(1, int(count))
    mode = str(train_cfg.get("window_sampling", "uniform")).lower()
    if mode not in {"energy", "energy_weighted", "top_energy"}:
        return rng.integers(0, max_start + 1, size=count)

    obs = y.detach().cpu().numpy().astype(np.float64, copy=False)
    energy = np.mean(obs * obs, axis=1)
    kernel = np.ones(max(1, int(window_length)), dtype=np.float64)
    window_energy = np.convolve(energy, kernel, mode="valid")
    if window_energy.size < max_start + 1:
        window_energy = np.pad(window_energy, (0, max_start + 1 - window_energy.size), mode="edge")
    weights = window_energy[: max_start + 1]
    if mode == "top_energy":
        fraction = float(train_cfg.get("window_sampling_top_fraction", 0.25))
        keep = max(1, int(round(weights.size * min(max(fraction, 0.01), 1.0))))
        threshold = np.partition(weights, weights.size - keep)[weights.size - keep]
        candidates = np.flatnonzero(weights >= threshold)
        if candidates.size:
            return rng.choice(candidates, size=count, replace=True)
    power = float(train_cfg.get("window_sampling_power", 1.0))
    floor_ratio = float(train_cfg.get("window_sampling_floor", 0.02))
    weights = np.maximum(weights, 0.0) ** max(power, 0.0)
    weights = weights + floor_ratio * max(float(np.mean(weights)), 1.0e-12)
    weights = weights / np.sum(weights)
    return rng.choice(np.arange(max_start + 1), size=count, replace=True, p=weights)


def run_lbfgs_refinement(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, object],
    *,
    log_callback=None,
) -> tuple[torch.nn.Module, list[dict[str, float]]]:
    train_cfg = config.get("training", {})
    direct_identifier = make_direct_from_identifier(identifier, config)
    optimizer = torch.optim.LBFGS(
        direct_identifier.parameters(),
        lr=float(train_cfg.get("lbfgs_lr", 0.8)),
        max_iter=1,
        history_size=int(train_cfg.get("lbfgs_history_size", 20)),
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-9,
        tolerance_change=1.0e-12,
    )
    rows: list[dict[str, float]] = []
    closure_calls = 0
    last_parts: dict[str, float] = {}
    last_good = copy.deepcopy(direct_identifier.state_dict())
    for step in range(int(train_cfg.get("lbfgs_steps", 20))):
        def closure() -> torch.Tensor:
            nonlocal closure_calls, last_parts
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            loss_inner, parts_inner, _ = filter_loss(direct_identifier, y, dt, sensor_idx, config)
            if not torch.isfinite(loss_inner):
                safe_loss = torch.zeros((), dtype=y.dtype, device=y.device, requires_grad=True) + 1.0e12
                safe_loss.backward()
                last_parts = {"innovation_loss": float("nan"), "prior_loss": float("nan")}
                return safe_loss
            last_parts = parts_inner
            loss_inner.backward()
            return loss_inner

        loss = optimizer.step(closure)
        finite_params = all(torch.all(torch.isfinite(p)).item() for p in direct_identifier.parameters())
        finite_loss = torch.is_tensor(loss) and torch.isfinite(loss.detach()).item()
        if not finite_params or not finite_loss:
            direct_identifier.load_state_dict(last_good)
            for group in optimizer.param_groups:
                group["lr"] = max(float(group["lr"]) * 0.5, 1.0e-3)
        else:
            last_good = copy.deepcopy(direct_identifier.state_dict())
        row = {
            "stage": "lbfgs",
            "step": float(step + 1),
            "loss": float(loss.detach()) if torch.is_tensor(loss) else float(loss),
            "closure_calls": float(closure_calls),
            **last_parts,
        }
        rows.append(row)
        if log_callback is not None:
            log_callback(step + 1, direct_identifier, row)
    return direct_identifier, rows


def recover_histories(
    dynamics: StructuralDynamicsBase,
    params: Mapping[str, torch.Tensor],
    x_hist: torch.Tensor,
) -> dict[str, np.ndarray]:
    with torch.no_grad():
        abs_acc = torch.stack([dynamics.recover_absolute_acceleration(x, params) for x in x_hist])
        story_force = torch.stack([dynamics.recover_internal_force(x, params) for x in x_hist])
        disp = x_hist[:, : dynamics.dof]
        vel = x_hist[:, dynamics.dof : 2 * dynamics.dof]
        if isinstance(dynamics, BoucWenShearDynamics):
            z = x_hist[:, 2 * dynamics.dof : 3 * dynamics.dof]
        else:
            z = torch.zeros_like(disp)
        pred_input = x_hist[:, -1]
    return {
        "disp": disp.detach().cpu().numpy(),
        "vel": vel.detach().cpu().numpy(),
        "z": z.detach().cpu().numpy(),
        "abs_acc": abs_acc.detach().cpu().numpy(),
        "story_force": story_force.detach().cpu().numpy(),
        "input": pred_input.detach().cpu().numpy(),
    }


def final_filter_rts(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, object],
) -> tuple[dict[str, np.ndarray], FilterResult]:
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    final_dtype = str(train_cfg.get("final_filter_dtype", "")).lower()
    eval_identifier = identifier
    eval_y = y
    if final_dtype in {"float64", "double"} and y.dtype != torch.float64:
        eval_identifier = copy.deepcopy(identifier).to(dtype=torch.float64)
        eval_y = y.to(dtype=torch.float64)
    elif final_dtype in {"float32", "single"} and y.dtype != torch.float32:
        eval_identifier = copy.deepcopy(identifier).to(dtype=torch.float32)
        eval_y = y.to(dtype=torch.float32)
    dynamics, result = run_filter(eval_identifier, eval_y, dt, sensor_idx, config)
    smoother = ExtendedRTS(covariance_jitter=float(config.get("filter", {}).get("covariance_jitter", 1.0e-8)))
    x_s, p_s = smoother.smooth(result)
    recovered = recover_histories(dynamics, eval_identifier.values(), x_s)
    ref_cfg = config.get("input_refinement", {}) if isinstance(config, Mapping) else {}
    if bool(ref_cfg.get("enabled", False)):
        q_mat, _ = make_q_r(dynamics, eval_y, config)
        input_idx = dynamics.state_dim() - 1
        structural_idx = [idx for idx in range(dynamics.state_dim()) if idx != input_idx]
        smoothed_input = torch.as_tensor(recovered["input"], dtype=x_s.dtype, device=x_s.device)
        refined_input, residual_before, residual_after, refinement_diagnostics = refine_unknown_input(
            smoothed_states=x_s,
            smoothed_covariances=p_s,
            smoothed_input=smoothed_input,
            final_parameters=eval_identifier.values(),
            transition_function=dynamics.discrete_transition,
            process_covariance=q_mat,
            input_state_index=input_idx,
            structural_state_indices=structural_idx,
            dt=dt,
            config=config,
        )
        recovered["input_smoothed"] = recovered["input"].copy()
        recovered["input_refined"] = refined_input.detach().cpu().numpy()
        recovered["input"] = recovered["input_refined"]
        recovered["transition_residual_before"] = residual_before.detach().cpu().numpy()
        recovered["transition_residual_after"] = residual_after.detach().cpu().numpy()
        recovered["input_refinement_diagnostics"] = refinement_diagnostics
    else:
        recovered["input_smoothed"] = recovered["input"].copy()
    recovered_filter = recover_histories(dynamics, eval_identifier.values(), result.x_filt)
    for key, value in recovered_filter.items():
        recovered[f"{key}_filter"] = value
    return recovered, result


def append_parameter_metrics(row: dict[str, object], identifier: torch.nn.Module) -> dict[str, object]:
    vals = current_parameter_numpy(identifier)
    row.update(
        {
            "m_mean": float(np.mean(vals["m"])),
            "k_mean": float(np.mean(vals["k"])),
            "c_mean": float(np.mean(vals["c"])),
            "alpha_mean": float(np.mean(vals.get("alpha", np.array([float("nan")])))),
            "beta_mean": float(np.mean(vals.get("beta", np.array([float("nan")])))),
            "gamma_mean": float(np.mean(vals.get("gamma", np.array([float("nan")])))),
            "n_bw_mean": float(np.mean(vals.get("n_bw", np.array([float("nan")])))),
        }
    )
    return row
