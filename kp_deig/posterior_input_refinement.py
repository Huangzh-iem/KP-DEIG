"""Posterior-consistent unknown-input refinement.

This module is a final post-processing step. It assumes structural
parameters and RTS/ERTS smoothed states are already fixed, and refines only
the scalar unknown input time history by enforcing one-step transition
consistency with the smoothed structural state.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch


TensorDict = Mapping[str, torch.Tensor]
TransitionFunction = Callable[[torch.Tensor, TensorDict, float], torch.Tensor]


def _cfg(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if config is None:
        return {}
    if "input_refinement" in config and isinstance(config["input_refinement"], Mapping):
        return config["input_refinement"]
    return config


def _as_index_tensor(indices: Any, *, device: torch.device) -> torch.Tensor:
    if isinstance(indices, torch.Tensor):
        return indices.to(device=device, dtype=torch.long)
    return torch.as_tensor(indices, dtype=torch.long, device=device)


def _second_difference_penalty(n: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if n < 3:
        return torch.zeros((n, n), dtype=dtype, device=device)
    d2 = torch.zeros((n - 2, n), dtype=dtype, device=device)
    rows = torch.arange(n - 2, device=device)
    d2[rows, rows] = 1.0
    d2[rows, rows + 1] = -2.0
    d2[rows, rows + 2] = 1.0
    return d2.T @ d2


def _roughness(input_history: torch.Tensor) -> torch.Tensor:
    if input_history.numel() < 3:
        return torch.zeros((), dtype=input_history.dtype, device=input_history.device)
    d2 = input_history[2:] - 2.0 * input_history[1:-1] + input_history[:-2]
    return torch.sqrt(torch.mean(d2 * d2))


def _safe_solve_spd(a_mat: torch.Tensor, b_vec: torch.Tensor, epsilon: float) -> tuple[torch.Tensor, str]:
    a_sym = 0.5 * (a_mat + a_mat.T)
    eye = torch.eye(a_sym.shape[0], dtype=a_sym.dtype, device=a_sym.device)
    a_reg = a_sym + float(epsilon) * eye
    try:
        chol = torch.linalg.cholesky(a_reg)
        sol = torch.cholesky_solve(b_vec.reshape(-1, 1), chol).reshape(-1)
        return sol, "cholesky"
    except RuntimeError:
        pass
    try:
        return torch.linalg.solve(a_reg, b_vec), "solve"
    except RuntimeError:
        pass
    return torch.linalg.lstsq(a_reg, b_vec).solution.reshape(-1), "lstsq"


def _objective(
    y_input: torch.Tensor,
    h_diag: torch.Tensor,
    b_dyn: torch.Tensor,
    y_smooth: torch.Tensor,
    inv_var_y: torch.Tensor,
    d2td2: torch.Tensor,
    *,
    lambda_post: float,
    lambda_time: float,
) -> torch.Tensor:
    dyn = torch.sum(h_diag * y_input * y_input - 2.0 * b_dyn * y_input)
    post = float(lambda_post) * torch.sum(inv_var_y * (y_input - y_smooth) ** 2)
    time = float(lambda_time) * (y_input @ d2td2 @ y_input)
    return dyn + post + time


def refine_unknown_input(
    smoothed_states: torch.Tensor,
    smoothed_covariances: torch.Tensor | None,
    smoothed_input: torch.Tensor,
    final_parameters: TensorDict,
    transition_function: TransitionFunction,
    process_covariance: torch.Tensor | None,
    input_state_index: int,
    structural_state_indices: Any,
    dt: float,
    config: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Refine scalar unknown input after RTS/ERTS smoothing.

    The optimization is performed in normalized variables and never reads or
    fits a ground-truth input.
    """

    ref_cfg = _cfg(config)
    enabled = bool(ref_cfg.get("enabled", True))
    epsilon = float(ref_cfg.get("epsilon", 1.0e-8))
    lambda_post = float(ref_cfg.get("lambda_post", 1.0))
    lambda_time = float(ref_cfg.get("lambda_time", 1.0e-3))
    covariance_weighting = str(ref_cfg.get("covariance_weighting", "diagonal")).lower()

    if smoothed_states.ndim != 2:
        raise ValueError("smoothed_states must be a 2-D tensor [time, state_dim].")
    n_time = int(smoothed_states.shape[0])
    if n_time != int(smoothed_input.numel()):
        raise ValueError("smoothed_input length must match smoothed_states time dimension.")

    if not enabled or n_time < 2:
        zero = torch.zeros((max(n_time - 1, 0),), dtype=smoothed_states.dtype, device=smoothed_states.device)
        diagnostics = {
            "enabled": False,
            "message": "posterior input refinement disabled or insufficient samples",
        }
        return smoothed_input.clone(), zero, zero.clone(), diagnostics

    dtype = smoothed_states.dtype
    device = smoothed_states.device
    input_idx = int(input_state_index)
    if input_idx < 0:
        input_idx = smoothed_states.shape[1] + input_idx
    struct_idx = _as_index_tensor(structural_state_indices, device=device)

    input_scale = torch.sqrt(torch.mean(smoothed_input * smoothed_input)).clamp(min=epsilon)
    xi = smoothed_states[:, struct_idx]
    state_scale = torch.sqrt(torch.mean(xi * xi, dim=0)).clamp(min=epsilon)

    if smoothed_covariances is None:
        var_ag = torch.ones((n_time,), dtype=dtype, device=device)
        covariance_fallback = True
    else:
        var_ag = smoothed_covariances[:, input_idx, input_idx].clamp(min=epsilon)
        covariance_fallback = False
    var_y = (var_ag / (input_scale * input_scale)).clamp(min=epsilon)
    inv_var_y = 1.0 / var_y

    if process_covariance is None:
        q_struct = torch.zeros((struct_idx.numel(), struct_idx.numel()), dtype=dtype, device=device)
        q_fallback = True
    else:
        q_struct = process_covariance.to(dtype=dtype, device=device)[struct_idx][:, struct_idx]
        q_fallback = False

    h_diag = torch.zeros((n_time,), dtype=dtype, device=device)
    b_dyn = torch.zeros((n_time,), dtype=dtype, device=device)
    residual_before = torch.zeros((n_time - 1,), dtype=dtype, device=device)
    residual_after_terms: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    y_smooth = smoothed_input / input_scale

    with torch.enable_grad():
        for k in range(n_time - 1):
            xk = smoothed_states[k]
            x_zero = xk.clone()
            x_zero[input_idx] = 0.0
            x_one = xk.clone()
            x_one[input_idx] = 1.0
            f_zero = transition_function(x_zero, final_parameters, float(dt))[struct_idx]
            f_one = transition_function(x_one, final_parameters, float(dt))[struct_idx]
            g_phys = f_one - f_zero
            d_phys = smoothed_states[k + 1, struct_idx] - f_zero

            if smoothed_covariances is None:
                sigma_diag = torch.ones_like(d_phys)
            else:
                x_zero_req = x_zero.detach().clone().requires_grad_(True)

                def trans_struct(state: torch.Tensor) -> torch.Tensor:
                    state0 = state.clone()
                    state0[input_idx] = 0.0
                    return transition_function(state0, final_parameters, float(dt))[struct_idx]

                try:
                    f_jac_full = torch.autograd.functional.jacobian(trans_struct, x_zero_req, create_graph=False)
                    f_struct = f_jac_full[:, struct_idx].detach()
                    p_k = smoothed_covariances[k][struct_idx][:, struct_idx].to(dtype=dtype, device=device)
                    p_next = smoothed_covariances[k + 1][struct_idx][:, struct_idx].to(dtype=dtype, device=device)
                    sigma_r = p_next + f_struct @ p_k @ f_struct.T + q_struct
                    sigma_diag = torch.diag(sigma_r).clamp(min=epsilon)
                except RuntimeError:
                    sigma_diag = torch.diag(q_struct).clamp(min=epsilon) if q_struct.numel() else torch.ones_like(d_phys)

            d_norm = d_phys / state_scale
            g_norm = g_phys * input_scale / state_scale
            if covariance_weighting == "none":
                w_diag = torch.ones_like(d_norm)
            else:
                sigma_norm_diag = (sigma_diag / (state_scale * state_scale)).clamp(min=epsilon)
                w_diag = 1.0 / sigma_norm_diag
            h_diag[k] = torch.sum(g_norm * w_diag * g_norm)
            b_dyn[k] = torch.sum(g_norm * w_diag * d_norm)
            before_vec_norm = d_norm - g_norm * y_smooth[k]
            residual_before[k] = torch.sqrt(torch.mean(w_diag * before_vec_norm * before_vec_norm))
            residual_after_terms.append((d_norm.detach(), g_norm.detach(), w_diag.detach(), state_scale.detach()))

    d2td2 = _second_difference_penalty(n_time, dtype=dtype, device=device)
    a_mat = torch.diag(h_diag) + lambda_post * torch.diag(inv_var_y) + lambda_time * d2td2
    a_mat = 0.5 * (a_mat + a_mat.T)
    a_mat = a_mat + epsilon * torch.eye(n_time, dtype=dtype, device=device)
    rhs = b_dyn + lambda_post * inv_var_y * y_smooth

    y_refined, solver = _safe_solve_spd(a_mat, rhs, epsilon)
    refined_input = y_refined * input_scale
    if not torch.all(torch.isfinite(refined_input)):
        raise FloatingPointError("refined_input contains NaN or Inf.")

    residual_after = torch.zeros_like(residual_before)
    for k, (d_norm, g_norm, w_diag, _) in enumerate(residual_after_terms):
        after_vec_norm = d_norm - g_norm * y_refined[k]
        residual_after[k] = torch.sqrt(torch.mean(w_diag * after_vec_norm * after_vec_norm))

    obj_before = _objective(
        y_smooth,
        h_diag,
        b_dyn,
        y_smooth,
        inv_var_y,
        d2td2,
        lambda_post=lambda_post,
        lambda_time=lambda_time,
    )
    obj_after = _objective(
        y_refined,
        h_diag,
        b_dyn,
        y_smooth,
        inv_var_y,
        d2td2,
        lambda_post=lambda_post,
        lambda_time=lambda_time,
    )

    rough_before = _roughness(smoothed_input)
    rough_after = _roughness(refined_input)
    rms_delta = torch.sqrt(torch.mean((refined_input - smoothed_input) ** 2))
    post_norm_corr = torch.abs(refined_input - smoothed_input) / torch.sqrt(var_ag.clamp(min=epsilon))
    mean_before = torch.mean(residual_before) if residual_before.numel() else torch.zeros((), dtype=dtype, device=device)
    mean_after = torch.mean(residual_after) if residual_after.numel() else torch.zeros((), dtype=dtype, device=device)
    reduction = 1.0 - mean_after / mean_before.clamp(min=epsilon)
    warnings: list[str] = []
    if mean_after > mean_before:
        warnings.append("transition residual did not decrease")
    if torch.max(post_norm_corr).detach().item() > float(ref_cfg.get("posterior_warning_threshold", 6.0)):
        warnings.append("large posterior-normalized input correction")

    diagnostics = {
        "enabled": True,
        "lambda_post": lambda_post,
        "lambda_time": lambda_time,
        "covariance_weighting": covariance_weighting,
        "temporal_order": int(ref_cfg.get("temporal_order", 2)),
        "epsilon": epsilon,
        "solver": solver,
        "covariance_fallback": covariance_fallback,
        "process_covariance_fallback": q_fallback,
        "input_scale": float(input_scale.detach().cpu()),
        "mean_transition_residual_before": float(mean_before.detach().cpu()),
        "mean_transition_residual_after": float(mean_after.detach().cpu()),
        "residual_reduction_ratio": float(reduction.detach().cpu()),
        "rms_refined_minus_smoothed_input": float(rms_delta.detach().cpu()),
        "input_roughness_before": float(rough_before.detach().cpu()),
        "input_roughness_after": float(rough_after.detach().cpu()),
        "maximum_posterior_normalized_correction": float(torch.max(post_norm_corr).detach().cpu()),
        "objective_before": float(obj_before.detach().cpu()),
        "objective_after": float(obj_after.detach().cpu()),
        "warnings": warnings,
    }
    return refined_input, residual_before, residual_after, diagnostics
