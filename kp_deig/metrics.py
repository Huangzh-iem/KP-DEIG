"""Metrics for nonlinear KF/GNN inverse experiments."""

from __future__ import annotations

import numpy as np

from .data import assemble_story


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    total = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)
    if total <= 1.0e-24:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / total)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def nrmse_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sqrt(np.mean(np.asarray(y_true, dtype=np.float64) ** 2)))
    return 100.0 * rmse(y_true, y_pred) / max(denom, 1.0e-12)


def corr_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if np.std(a) <= 1.0e-12 or np.std(b) <= 1.0e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rel_percent(pred: np.ndarray, true: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    return float(100.0 * np.mean(np.abs((pred - true) / np.maximum(np.abs(true), 1.0e-12))))


def matrix_rel_percent(pred: np.ndarray, true: np.ndarray) -> float:
    return float(100.0 * np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1.0e-12))


def dominant_frequency(signal: np.ndarray, dt: float) -> float:
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    if signal.size < 3:
        return float("nan")
    spec = np.abs(np.fft.rfft(signal - np.mean(signal)))
    freq = np.fft.rfftfreq(signal.size, dt)
    if spec.size <= 1:
        return float("nan")
    idx = int(np.argmax(spec[1:]) + 1)
    return float(freq[idx])


def loop_area(delta: np.ndarray, force: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    force = np.asarray(force, dtype=np.float64).reshape(-1)
    if delta.size < 2:
        return float("nan")
    return float(abs(np.trapezoid(force, delta)))


def summarize_metrics(
    data: dict[str, np.ndarray],
    recovered: dict[str, np.ndarray],
    params: dict[str, np.ndarray],
    sensor_idx: np.ndarray,
) -> dict[str, float]:
    true_params = data["true_params"]
    dof = data["disp"].shape[1]
    all_idx = np.arange(dof)
    unobs_idx = np.setdiff1d(all_idx, sensor_idx)
    m_true = true_params["m"]
    k_true = true_params["k"]
    c_true = true_params["c"]
    m_pred = params["m"]
    k_pred = params["k"]
    c_pred = params["c"]
    row = {
        "disp_r2": r2_score(data["disp"], recovered["disp"]),
        "disp_rmse": rmse(data["disp"], recovered["disp"]),
        "vel_r2": r2_score(data["vel"], recovered["vel"]),
        "vel_rmse": rmse(data["vel"], recovered["vel"]),
        "abs_acc_r2": r2_score(data["abs_acc"], recovered["abs_acc"]),
        "abs_acc_rmse": rmse(data["abs_acc"], recovered["abs_acc"]),
        "obs_abs_acc_r2": r2_score(data["abs_acc"][:, sensor_idx], recovered["abs_acc"][:, sensor_idx]),
        "input_r2": r2_score(data["input"], recovered["input"]),
        "input_corr": corr_score(data["input"], recovered["input"]),
        "input_nrmse_percent": 100.0 * rmse(data["input"], recovered["input"]) / max(float(np.sqrt(np.mean(data["input"] ** 2))), 1.0e-12),
        "pga_relative_error_percent": 100.0
        * abs(float(np.max(np.abs(recovered["input"]))) - float(np.max(np.abs(data["input"]))))
        / max(float(np.max(np.abs(data["input"]))), 1.0e-12),
        "dominant_frequency_error_hz": abs(
            dominant_frequency(data["input"], float(np.median(np.diff(data["time"]))))
            - dominant_frequency(recovered["input"], float(np.median(np.diff(data["time"]))))
        ),
        "mass_vector_relative_error_percent": rel_percent(m_pred, m_true),
        "stiffness_vector_relative_error_percent": rel_percent(k_pred, k_true),
        "damping_vector_relative_error_percent": rel_percent(c_pred, c_true),
        "m_matrix_fro_error_percent": matrix_rel_percent(np.diag(m_pred), np.diag(m_true)),
        "k_matrix_fro_error_percent": matrix_rel_percent(assemble_story(k_pred), assemble_story(k_true)),
        "c_matrix_fro_error_percent": matrix_rel_percent(assemble_story(c_pred), assemble_story(c_true)),
    }
    if unobs_idx.size > 0:
        row["unobs_abs_acc_r2"] = r2_score(data["abs_acc"][:, unobs_idx], recovered["abs_acc"][:, unobs_idx])
        row["unobs_disp_r2"] = r2_score(data["disp"][:, unobs_idx], recovered["disp"][:, unobs_idx])
        row["unobs_vel_r2"] = r2_score(data["vel"][:, unobs_idx], recovered["vel"][:, unobs_idx])
    alpha_true = np.asarray(true_params.get("alpha", [np.nan]), dtype=np.float64)
    if np.isfinite(alpha_true).all() and np.nanmax(np.abs(alpha_true)) > 0.0:
        for key, label in [("alpha", "alpha"), ("beta", "beta"), ("gamma", "gamma"), ("n_bw", "n_bw")]:
            true_val = np.broadcast_to(np.asarray(true_params[key], dtype=np.float64), np.asarray(params[key]).shape)
            row[f"{label}_relative_error_percent"] = rel_percent(params[key], true_val)
        row["hysteretic_force_rmse"] = rmse(data["story_force"], recovered["story_force"])
        row["restoring_force_correlation"] = corr_score(data["story_force"], recovered["story_force"])
        true_area = loop_area(data["disp"][:, 0], data["story_force"][:, 0])
        pred_area = loop_area(recovered["disp"][:, 0], recovered["story_force"][:, 0])
        row["hysteresis_loop_area_error_percent"] = 100.0 * abs(pred_area - true_area) / max(abs(true_area), 1.0e-12)
    return {key: float(value) for key, value in row.items()}
