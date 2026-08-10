"""Hybrid refinement objective for improved Proposed-KF diagnostics."""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .diagnostics import nis_diagnostics
from .dynamics import incidence_matrix_torch
from .filters import innovation_loss as nis_innovation_loss
from .metrics import summarize_metrics
from .parameters import current_parameter_numpy
from .rollout_consistency import rollout_loss_by_horizon, smoothed_state_for_rollout
from .training import filter_loss, final_filter_rts, run_filter


def _logs(identifier: torch.nn.Module) -> dict[str, torch.Tensor]:
    if hasattr(identifier, "current_log_scales"):
        return identifier.current_log_scales()
    return {}


def nominal_prior_loss(identifier: torch.nn.Module) -> torch.Tensor:
    logs = _logs(identifier)
    terms = []
    scales = {"mass": 0.30, "stiffness": 0.35, "damping": 0.35}
    for key, value in logs.items():
        if key in scales:
            terms.append(torch.mean((value / scales[key]) ** 2))
    if not terms:
        vals = identifier.values()
        return torch.zeros((), dtype=vals["m"].dtype, device=vals["m"].device)
    return torch.mean(torch.stack([term.reshape(()) for term in terms]))


def second_order_trend_loss(identifier: torch.nn.Module, *, trend_scale: float = 0.05, huber_delta: float = 0.05) -> torch.Tensor:
    vals = identifier.values()
    terms = []
    for key in ["m", "k", "c"]:
        p = vals[key].reshape(-1).clamp(min=1.0e-12)
        if p.numel() < 3:
            continue
        logp = torch.log(p)
        d2 = logp[2:] - 2.0 * logp[1:-1] + logp[:-2]
        terms.append(torch.nn.functional.huber_loss(d2, torch.zeros_like(d2), delta=float(huber_delta), reduction="mean"))
    if not terms:
        return torch.zeros((), dtype=vals["m"].dtype, device=vals["m"].device)
    return float(trend_scale) * torch.mean(torch.stack(terms))


def observed_modal_loss(identifier: torch.nn.Module, config: Mapping[str, Any]) -> torch.Tensor:
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    if "legacy_modal_omega_target" not in train_cfg:
        vals = identifier.values()
        return torch.zeros((), dtype=vals["m"].dtype, device=vals["m"].device)
    vals = identifier.values()
    m = vals["m"].reshape(-1)
    k = vals["k"].reshape(-1)
    b_mat = incidence_matrix_torch(k.numel(), dtype=k.dtype, device=k.device)
    mass = torch.diag(m)
    stiffness = b_mat.T @ (k.reshape(-1, 1) * b_mat)
    eigvals = torch.linalg.eigvals(torch.linalg.solve(mass, stiffness)).real
    eigvals = torch.sort(torch.clamp(eigvals, min=1.0e-10)).values
    omega = torch.sqrt(eigvals)
    target = torch.as_tensor(train_cfg["legacy_modal_omega_target"], dtype=k.dtype, device=k.device).reshape(-1).detach()
    count = min(omega.numel(), target.numel())
    if count == 0:
        return torch.zeros((), dtype=k.dtype, device=k.device)
    return torch.mean(torch.log(omega[:count] / target[:count].clamp(min=1.0e-12)) ** 2)


def innovation_loss_on_mask(result, y: torch.Tensor, mask: np.ndarray, *, mode: str = "legacy_mse") -> tuple[torch.Tensor, dict[str, float]]:
    idx = torch.as_tensor(np.flatnonzero(np.asarray(mask, dtype=bool)), dtype=torch.long, device=y.device)
    idx = idx[idx > 0]
    if idx.numel() == 0:
        zero = torch.zeros((), dtype=y.dtype, device=y.device)
        return zero, {"innovation_loss": 0.0}
    if mode == "nis":
        # Compute a masked NIS manually.
        terms = []
        for i in idx.detach().cpu().numpy().tolist():
            loss_i, _ = nis_innovation_loss(
                type("Tmp", (), {"innovations": result.innovations[i : i + 1], "s_mats": result.s_mats[i : i + 1]})(),
                mode="nis",
                start=0,
            )
            terms.append(loss_i)
        loss = torch.mean(torch.stack(terms))
        return loss, {"innovation_loss": float(loss.detach())}
    acc_scale = torch.clamp(torch.max(torch.abs(y)).detach(), min=1.0e-2)
    innov = result.innovations[idx]
    loss = torch.mean((innov / acc_scale) ** 2)
    return loss, {"innovation_loss": float(loss.detach())}


def hybrid_objective(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, Any],
    mask: np.ndarray,
    *,
    x_smooth_for_rollout: torch.Tensor | None,
    include_rollout: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    improved = config.get("improved", {}) if isinstance(config, Mapping) else {}
    dynamics, result = run_filter(identifier, y, dt, sensor_idx, config)
    innov, parts = innovation_loss_on_mask(result, y, mask, mode=str(improved.get("innovation_loss", "legacy_mse")))
    modal = observed_modal_loss(identifier, config)
    trend = second_order_trend_loss(
        identifier,
        trend_scale=float(improved.get("trend_scale", 0.05)),
        huber_delta=float(improved.get("trend_huber_delta", 0.05)),
    )
    nominal = nominal_prior_loss(identifier)
    rollout = torch.zeros((), dtype=y.dtype, device=y.device)
    rollout_parts: dict[str, float] = {}
    if include_rollout and x_smooth_for_rollout is not None and float(improved.get("lambda_roll", 1.0)) > 0.0:
        rollout, rollout_parts = rollout_loss_by_horizon(
            dynamics,
            identifier,
            y,
            x_smooth_for_rollout,
            dt,
            mask,
            r_scale=float(config.get("filter", {}).get("r_scale", 2.0)),
            noise_ratio=float(config.get("data", {}).get("noise", {}).get("level", 0.02)),
            horizons=tuple(improved.get("rollout_horizons", [10, 40, 100])),
            weights=tuple(improved.get("rollout_weights", [0.2, 0.3, 0.5])),
            max_anchors_per_horizon=int(improved.get("rollout_max_anchors", 12)),
        )
    loss = (
        float(improved.get("lambda_innov", 1.0)) * innov
        + float(improved.get("lambda_roll", 1.0)) * rollout
        + float(improved.get("lambda_modal", 1.0)) * modal
        + trend
        + float(improved.get("lambda_prior", 0.05)) * nominal
    )
    out = {
        **parts,
        **rollout_parts,
        "modal_proxy_loss": float(modal.detach()),
        "second_order_trend_loss": float(trend.detach()),
        "nominal_prior_loss": float(nominal.detach()),
        "total_loss": float(loss.detach()),
    }
    out.update(nis_diagnostics(result))
    return loss, out


def parameter_update_norm(before: Mapping[str, np.ndarray], after: Mapping[str, np.ndarray]) -> float:
    vals = []
    for key in ["m", "k", "c"]:
        a = np.asarray(before[key], dtype=np.float64).reshape(-1)
        b = np.asarray(after[key], dtype=np.float64).reshape(-1)
        vals.append(np.linalg.norm(np.log(np.maximum(b, 1.0e-12) / np.maximum(a, 1.0e-12))))
    return float(np.linalg.norm(np.asarray(vals)))


def gradient_norms(identifier: torch.nn.Module) -> dict[str, float]:
    out = {}
    total_sq = 0.0
    for name, param in identifier.named_parameters():
        if param.grad is None:
            continue
        value = float(torch.linalg.norm(param.grad.detach()).cpu())
        out[f"grad_norm_{name}"] = value
        total_sq += value * value
    out["grad_norm_total"] = math.sqrt(total_sq)
    return out


def evaluate_candidate(
    label: str,
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, Any],
    data: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
) -> dict[str, Any]:
    with torch.no_grad():
        _, x_smooth, _ = smoothed_state_for_rollout(identifier, y, dt, sensor_idx, config)
    with torch.no_grad():
        _, train_parts = hybrid_objective(identifier, y, dt, sensor_idx, config, train_mask, x_smooth_for_rollout=x_smooth)
        _, val_parts = hybrid_objective(identifier, y, dt, sensor_idx, config, val_mask, x_smooth_for_rollout=x_smooth)
        recovered, result = final_filter_rts(identifier, y, dt, sensor_idx, config)
    params = current_parameter_numpy(identifier)
    metrics = summarize_metrics(dict(data), recovered, params, sensor_idx)
    return {
        "candidate_label": label,
        "validation_objective": float(val_parts["total_loss"]),
        "validation_innovation_loss": float(val_parts.get("innovation_loss", float("nan"))),
        "validation_rollout_loss": float(val_parts.get("rollout_loss", float("nan"))),
        "modal_proxy_error": float(val_parts.get("modal_proxy_loss", float("nan"))),
        "training_objective": float(train_parts["total_loss"]),
        **metrics,
        **nis_diagnostics(result),
    }


def run_hybrid_lbfgs(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, Any],
    data: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    *,
    run_label: str,
    max_steps: int = 8,
    selection_steps: Sequence[int] = (3, 5, 8),
) -> tuple[torch.nn.Module, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    optimizer = torch.optim.LBFGS(
        identifier.parameters(),
        lr=float(config.get("training", {}).get("lbfgs_lr", 0.8)),
        max_iter=1,
        history_size=int(config.get("training", {}).get("lbfgs_history_size", 20)),
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-9,
        tolerance_change=1.0e-12,
    )
    history: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    best_state = copy.deepcopy(identifier.state_dict())
    best_candidate: dict[str, Any] | None = None
    closure_calls = 0
    start_time = time.perf_counter()
    prev_params = current_parameter_numpy(identifier)
    selection_set = {int(v) for v in selection_steps}
    for step in range(1, int(max_steps) + 1):
        with torch.no_grad():
            _, x_smooth, _ = smoothed_state_for_rollout(identifier, y, dt, sensor_idx, config)
        last_parts: dict[str, float] = {}
        last_grad: dict[str, float] = {}

        def closure() -> torch.Tensor:
            nonlocal closure_calls, last_parts, last_grad
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            loss_inner, parts_inner = hybrid_objective(
                identifier,
                y,
                dt,
                sensor_idx,
                config,
                train_mask,
                x_smooth_for_rollout=x_smooth,
                include_rollout=True,
            )
            loss_inner.backward()
            last_parts = parts_inner
            last_grad = gradient_norms(identifier)
            return loss_inner

        loss = optimizer.step(closure)
        now_params = current_parameter_numpy(identifier)
        candidate = evaluate_candidate(
            f"{run_label}_step_{step}",
            identifier,
            y,
            dt,
            sensor_idx,
            config,
            data,
            train_mask,
            val_mask,
        )
        update_norm = parameter_update_norm(prev_params, now_params)
        prev_params = now_params
        row = {
            "method_path": run_label,
            "step": step,
            "eligible_for_selection": step in selection_set,
            "elapsed_sec": float(time.perf_counter() - start_time),
            "closure_calls": closure_calls,
            "optimizer_loss_returned": float(loss.detach()) if torch.is_tensor(loss) else float(loss),
            "parameter_update_norm": update_norm,
            **last_parts,
            **last_grad,
            **candidate,
        }
        history.append(row)
        if step in selection_set:
            candidates.append(row)
            if best_candidate is None or float(row["validation_objective"]) < float(best_candidate["validation_objective"]):
                best_candidate = dict(row)
                best_state = copy.deepcopy(identifier.state_dict())
        print(
            f"  {run_label} hybrid {step:02d}/{max_steps:02d} "
            f"train={row.get('total_loss', float('nan')):.4e} val={row['validation_objective']:.4e}",
            flush=True,
        )
    identifier.load_state_dict(best_state)
    if best_candidate is None:
        best_candidate = history[-1]
    return identifier, best_candidate, history, candidates


def run_original_lbfgs_with_validation(
    identifier: torch.nn.Module,
    y: torch.Tensor,
    dt: float,
    sensor_idx: np.ndarray,
    config: Mapping[str, Any],
    data: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    *,
    run_label: str = "D0",
    max_steps: int = 8,
    selection_steps: Sequence[int] = (3, 5, 8),
) -> tuple[torch.nn.Module, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    optimizer = torch.optim.LBFGS(
        identifier.parameters(),
        lr=float(config.get("training", {}).get("lbfgs_lr", 0.8)),
        max_iter=1,
        history_size=int(config.get("training", {}).get("lbfgs_history_size", 20)),
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-9,
        tolerance_change=1.0e-12,
    )
    history = []
    candidates = []
    best_state = copy.deepcopy(identifier.state_dict())
    best_candidate: dict[str, Any] | None = None
    closure_calls = 0
    start_time = time.perf_counter()
    prev_params = current_parameter_numpy(identifier)
    selection_set = {int(v) for v in selection_steps}
    for step in range(1, int(max_steps) + 1):
        last_parts = {}
        last_grad = {}

        def closure() -> torch.Tensor:
            nonlocal closure_calls, last_parts, last_grad
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            loss_inner, parts_inner, _ = filter_loss(identifier, y, dt, sensor_idx, config)
            loss_inner.backward()
            last_parts = parts_inner
            last_grad = gradient_norms(identifier)
            return loss_inner

        loss = optimizer.step(closure)
        now_params = current_parameter_numpy(identifier)
        with torch.no_grad():
            _, x_smooth, _ = smoothed_state_for_rollout(identifier, y, dt, sensor_idx, config)
            _, val_parts = hybrid_objective(identifier, y, dt, sensor_idx, config, val_mask, x_smooth_for_rollout=x_smooth)
            recovered, result = final_filter_rts(identifier, y, dt, sensor_idx, config)
        metrics = summarize_metrics(dict(data), recovered, now_params, sensor_idx)
        update_norm = parameter_update_norm(prev_params, now_params)
        prev_params = now_params
        row = {
            "method_path": run_label,
            "step": step,
            "eligible_for_selection": step in selection_set,
            "elapsed_sec": float(time.perf_counter() - start_time),
            "closure_calls": closure_calls,
            "optimizer_loss_returned": float(loss.detach()) if torch.is_tensor(loss) else float(loss),
            "parameter_update_norm": update_norm,
            "validation_objective": float(val_parts["total_loss"]),
            "validation_innovation_loss": float(val_parts.get("innovation_loss", float("nan"))),
            "validation_rollout_loss": float(val_parts.get("rollout_loss", float("nan"))),
            "modal_proxy_error": float(val_parts.get("modal_proxy_loss", float("nan"))),
            **last_parts,
            **last_grad,
            **metrics,
            **nis_diagnostics(result),
        }
        history.append(row)
        if step in selection_set:
            candidates.append(row)
            if best_candidate is None or float(row["validation_objective"]) < float(best_candidate["validation_objective"]):
                best_candidate = dict(row)
                best_state = copy.deepcopy(identifier.state_dict())
        print(
            f"  {run_label} original {step:02d}/{max_steps:02d} "
            f"loss={row.get('innovation_loss', float('nan')):.4e} val={row['validation_objective']:.4e}",
            flush=True,
        )
    identifier.load_state_dict(best_state)
    if best_candidate is None:
        best_candidate = history[-1]
    return identifier, best_candidate, history, candidates
