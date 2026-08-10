"""Independent simulation data for linear and Bouc-Wen inverse experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

DEFAULT_DOF = 8
DEFAULT_DURATION = 2.0
DEFAULT_DT = 0.01
DEFAULT_SEED = 20260708
PGA_TARGET = 3.0


def incidence_matrix(n: int) -> np.ndarray:
    b_mat = np.zeros((n, n), dtype=np.float64)
    b_mat[0, 0] = 1.0
    for i in range(1, n):
        b_mat[i, i - 1] = -1.0
        b_mat[i, i] = 1.0
    return b_mat


def assemble_story(values: np.ndarray) -> np.ndarray:
    b_mat = incidence_matrix(len(values))
    return b_mat.T @ np.diag(values) @ b_mat


def default_story_values(dof: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.full(dof, 1.0e3), np.full(dof, 2.0e6), np.full(dof, 1.0e4)


def normalize_pga(acc: np.ndarray, target: float = PGA_TARGET) -> np.ndarray:
    acc = np.asarray(acc, dtype=np.float64)
    peak = float(np.max(np.abs(acc)))
    return acc if peak <= 1.0e-12 else acc * (float(target) / peak)


def synthetic_ground_motion(time: np.ndarray) -> np.ndarray:
    """Deterministic fallback used only when no recorded motion is supplied."""
    time = np.asarray(time, dtype=np.float64)
    envelope = (1.0 - np.exp(-3.0 * time)) * np.exp(-0.25 * time)
    acc = envelope * (
        np.sin(2.0 * np.pi * 1.25 * time)
        + 0.45 * np.sin(2.0 * np.pi * 3.4 * time + 0.4)
        + 0.20 * np.sin(2.0 * np.pi * 6.2 * time + 1.1)
    )
    return normalize_pga(acc)


def _load_ground_motion_file(
    path: str | Path,
    duration: float,
    dt: float,
    *,
    units: str = "g",
    normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a one- or two-column recorded ground motion on the requested grid.

    Two-column files are interpreted as ``time, acceleration``.  One-column
    files use ``dt`` as their native sampling interval.  Recorded motions are
    not amplitude-normalized unless the configuration explicitly requests it.
    """

    motion_path = Path(path).expanduser().resolve()
    if not motion_path.is_file():
        raise FileNotFoundError(f"Ground-motion file does not exist: {motion_path}")
    raw = np.loadtxt(motion_path, dtype=np.float64)
    if raw.ndim == 1:
        acc_raw = raw.reshape(-1)
        time_raw = np.arange(acc_raw.size, dtype=np.float64) * float(dt)
    elif raw.shape[1] >= 2:
        time_raw = raw[:, 0].astype(np.float64)
        acc_raw = raw[:, 1].astype(np.float64)
    else:
        raise ValueError(f"Cannot parse ground-motion file: {motion_path}")
    if time_raw.size and time_raw[0] > 0.0 and np.isclose(time_raw[0], float(dt), rtol=1.0e-4, atol=1.0e-10):
        # Many PEER-style text files label the first sample as dt.  Internally
        # use a zero-based time grid without duplicating or dropping samples.
        time_raw = time_raw - time_raw[0]
    units_key = str(units).strip().lower().replace("/", "_")
    if units_key in {"g", "gravity"}:
        acc_raw = acc_raw * 9.80665
    elif units_key not in {"m_s2", "m_s^2", "mps2", "si"}:
        raise ValueError(f"Unsupported ground-motion units: {units}")
    target_time = np.arange(0.0, float(duration) + 0.5 * float(dt), float(dt))
    if target_time[-1] > time_raw[-1] + 0.5 * float(dt):
        raise ValueError(
            f"Requested duration {duration:g}s exceeds recorded duration "
            f"{time_raw[-1]:g}s for {motion_path.name}."
        )
    acc = np.interp(target_time, time_raw, acc_raw)
    if normalize:
        acc = normalize_pga(acc)
    return target_time, acc


def ground_motion(
    event: str,
    duration: float,
    dt: float,
    *,
    file_path: str | Path | None = None,
    units: str = "g",
    normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if file_path is not None:
        return _load_ground_motion_file(file_path, duration, dt, units=units, normalize=normalize)
    target_time = np.arange(0.0, float(duration) + 0.5 * float(dt), float(dt))
    return target_time, synthetic_ground_motion(target_time)


def _linear_acc(u: np.ndarray, v: np.ndarray, ag: float, mass: np.ndarray, damping: np.ndarray, stiffness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    abs_acc = np.linalg.solve(mass, -(damping @ v + stiffness @ u))
    rel_acc = abs_acc - ag
    return rel_acc, abs_acc


def simulate_linear(time_grid: np.ndarray, ag: np.ndarray, m: np.ndarray, k: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
    dof = len(m)
    mass = np.diag(m)
    stiffness = assemble_story(k)
    damping = assemble_story(c)
    u = np.zeros(dof)
    v = np.zeros(dof)
    disp = np.zeros((time_grid.size, dof))
    vel = np.zeros_like(disp)
    rel_acc = np.zeros_like(disp)
    abs_acc = np.zeros_like(disp)
    rel_acc[0], abs_acc[0] = _linear_acc(u, v, ag[0], mass, damping, stiffness)
    for i in range(1, time_grid.size):
        h = float(time_grid[i] - time_grid[i - 1])
        ag_i = float(ag[i - 1])

        def rhs(state: np.ndarray) -> np.ndarray:
            uu = state[:dof]
            vv = state[dof:]
            aa, _ = _linear_acc(uu, vv, ag_i, mass, damping, stiffness)
            return np.concatenate([vv, aa])

        state = np.concatenate([u, v])
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        u = state[:dof]
        v = state[dof:]
        disp[i] = u
        vel[i] = v
        rel_acc[i], abs_acc[i] = _linear_acc(u, v, ag[i], mass, damping, stiffness)
    z = np.zeros_like(disp)
    q_story = (incidence_matrix(dof) @ disp.T).T * k.reshape(1, -1)
    return {"disp": disp, "vel": vel, "z": z, "rel_acc": rel_acc, "abs_acc": abs_acc, "story_force": q_story}


def _boucwen_quantities(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    m: np.ndarray,
    k: np.ndarray,
    c: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_mat = incidence_matrix(len(m))
    mass = np.diag(m)
    damping = assemble_story(c)
    delta = b_mat @ u
    delta_dot = b_mat @ v
    q_story = alpha * k * delta + (1.0 - alpha) * k * z
    abs_acc = np.linalg.solve(mass, -(damping @ v + b_mat.T @ q_story))
    return delta, delta_dot, q_story, abs_acc, mass, damping


def simulate_boucwen(
    time_grid: np.ndarray,
    ag: np.ndarray,
    m: np.ndarray,
    k: np.ndarray,
    c: np.ndarray,
    *,
    alpha: float | np.ndarray,
    beta: float | np.ndarray,
    gamma: float | np.ndarray,
    n_bw: float | np.ndarray,
    eps: float = 1.0e-8,
) -> dict[str, np.ndarray]:
    dof = len(m)
    alpha_v = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (dof,))
    beta_v = np.broadcast_to(np.asarray(beta, dtype=np.float64), (dof,))
    gamma_v = np.broadcast_to(np.asarray(gamma, dtype=np.float64), (dof,))
    n_v = np.broadcast_to(np.asarray(n_bw, dtype=np.float64), (dof,))
    b_mat = incidence_matrix(dof)
    mass = np.diag(m)
    damping = assemble_story(c)
    u = np.zeros(dof)
    v = np.zeros(dof)
    z = np.zeros(dof)
    disp = np.zeros((time_grid.size, dof))
    vel = np.zeros_like(disp)
    z_hist = np.zeros_like(disp)
    rel_acc = np.zeros_like(disp)
    abs_acc = np.zeros_like(disp)
    q_hist = np.zeros_like(disp)

    _, _, q0, abs0, _, _ = _boucwen_quantities(u, v, z, m, k, c, alpha_v)
    abs_acc[0] = abs0
    rel_acc[0] = abs0 - ag[0]
    q_hist[0] = q0
    for i in range(1, time_grid.size):
        h = float(time_grid[i] - time_grid[i - 1])
        ag_i = float(ag[i - 1])

        def rhs(state: np.ndarray) -> np.ndarray:
            uu = state[:dof]
            vv = state[dof : 2 * dof]
            zz = state[2 * dof :]
            delta = b_mat @ uu
            delta_dot = b_mat @ vv
            q_story = alpha_v * k * delta + (1.0 - alpha_v) * k * zz
            abs_a = np.linalg.solve(mass, -(damping @ vv + b_mat.T @ q_story))
            dv = abs_a - ag_i
            abs_z = np.sqrt(zz * zz + eps)
            abs_dv = np.sqrt(delta_dot * delta_dot + eps)
            dz = delta_dot - beta_v * abs_dv * np.power(abs_z, n_v - 1.0) * zz - gamma_v * delta_dot * np.power(abs_z, n_v)
            return np.concatenate([vv, dv, dz])

        state = np.concatenate([u, v, z])
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        u = state[:dof]
        v = state[dof : 2 * dof]
        z = state[2 * dof :]
        _, _, q_story, abs_a, _, _ = _boucwen_quantities(u, v, z, m, k, c, alpha_v)
        disp[i] = u
        vel[i] = v
        z_hist[i] = z
        abs_acc[i] = abs_a
        rel_acc[i] = abs_a - ag[i]
        q_hist[i] = q_story
    return {"disp": disp, "vel": vel, "z": z_hist, "rel_acc": rel_acc, "abs_acc": abs_acc, "story_force": q_hist}


def add_noise_with_info(clean: np.ndarray, cfg: Mapping[str, object], seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    noise_type = str(cfg.get("type", "gaussian"))
    level = float(cfg.get("level", 0.02))
    rms = np.sqrt(np.mean(clean * clean, axis=0))
    sigma = np.maximum(level * rms, 1.0e-12)
    info: dict[str, np.ndarray] = {
        "noise_sigma": np.broadcast_to(sigma, clean.shape).copy(),
        "outlier_mask": np.zeros(clean.shape, dtype=bool),
    }
    if noise_type == "gaussian":
        return clean + rng.normal(0.0, sigma, size=clean.shape), info
    if noise_type == "mixed_gaussian":
        p = float(cfg.get("mix_probability", 0.10))
        scale2 = float(cfg.get("large_sigma_scale", 8.0))
        mask = rng.random(clean.shape) < p
        sigma_full = np.broadcast_to(sigma, clean.shape)
        noise = rng.normal(0.0, sigma, size=clean.shape)
        noise[mask] = rng.normal(0.0, scale2 * sigma_full[mask], size=int(np.sum(mask)))
        info["outlier_mask"] = mask
        return clean + noise, info
    if noise_type == "gamma":
        shape = float(cfg.get("gamma_shape", 2.0))
        raw = rng.gamma(shape, sigma / max(shape, 1.0e-12), size=clean.shape)
        raw = raw - np.mean(raw, axis=0, keepdims=True)
        return clean + raw, info
    if noise_type == "impulsive_outlier":
        out = clean + rng.normal(0.0, sigma, size=clean.shape)
        ratio = float(cfg.get("outlier_ratio", 0.02))
        scale = float(cfg.get("outlier_scale", 8.0))
        mask = rng.random(clean.shape) < ratio
        signs = rng.choice([-1.0, 1.0], size=clean.shape)
        out[mask] += signs[mask] * scale * np.broadcast_to(sigma, clean.shape)[mask]
        info["outlier_mask"] = mask
        return out, info
    raise ValueError(f"Unsupported noise.type: {noise_type}")


def add_noise(clean: np.ndarray, cfg: Mapping[str, object], seed: int) -> np.ndarray:
    noisy, _ = add_noise_with_info(clean, cfg, seed)
    return noisy


def add_legacy_base_abs_acc_noise(data: Mapping[str, np.ndarray], sensor_idx: np.ndarray, cfg: Mapping[str, object], seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Match the legacy base.add_observation_noise RNG order.

    The old scripts draw displacement noise first and absolute-acceleration
    noise second from the same RNG. This helper keeps that behavior for
    migration diagnostics without changing the standard Chapter 6 path.
    """

    rng = np.random.default_rng(seed)
    level = float(cfg.get("level", 0.02))
    out_abs = None
    info_abs: dict[str, np.ndarray] | None = None
    for key in ("disp", "abs_acc"):
        clean = np.asarray(data[key][:, sensor_idx], dtype=np.float64)
        rms = np.sqrt(np.mean(clean * clean, axis=0))
        sigma = np.maximum(level * rms, 1.0e-12)
        noisy = clean + rng.normal(0.0, sigma, size=clean.shape)
        if key == "abs_acc":
            out_abs = noisy
            info_abs = {
                "noise_sigma": np.broadcast_to(sigma, clean.shape).copy(),
                "outlier_mask": np.zeros(clean.shape, dtype=bool),
            }
    if out_abs is None or info_abs is None:
        raise RuntimeError("Legacy absolute-acceleration noise generation failed.")
    return out_abs, info_abs


def generate_dataset(config: Mapping[str, object]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    data_cfg = config.get("data", {})
    dyn_cfg = config.get("dynamics", {})
    true_cfg = config.get("true_parameters", {})
    dof = int(data_cfg.get("dof", DEFAULT_DOF))
    duration = float(data_cfg.get("duration", DEFAULT_DURATION))
    dt = float(data_cfg.get("dt", DEFAULT_DT))
    event = str(data_cfg.get("event", "Example3"))
    time_grid, ag = ground_motion(
        event,
        duration,
        dt,
        file_path=data_cfg.get("ground_motion_file"),
        units=str(data_cfg.get("ground_motion_units", "g")),
        normalize=bool(data_cfg.get("normalize_ground_motion", False)),
    )
    ag = ag * float(data_cfg.get("input_scale", 1.0))
    m0, k0, c0 = default_story_values(dof)
    m = np.asarray(true_cfg.get("m", m0), dtype=np.float64)
    k = np.asarray(true_cfg.get("k", k0), dtype=np.float64)
    c = np.asarray(true_cfg.get("c", c0), dtype=np.float64)
    model_type = str(dyn_cfg.get("model_type", "linear"))
    if model_type == "linear":
        response = simulate_linear(time_grid, ag, m, k, c)
        nl = {"alpha": np.array([0.0]), "beta": np.array([0.0]), "gamma": np.array([0.0]), "n_bw": np.array([1.0])}
    else:
        nl = {
            "alpha": np.asarray(true_cfg.get("alpha", 0.12), dtype=np.float64).reshape(-1),
            "beta": np.asarray(true_cfg.get("beta", 0.55), dtype=np.float64).reshape(-1),
            "gamma": np.asarray(true_cfg.get("gamma", 0.45), dtype=np.float64).reshape(-1),
            "n_bw": np.asarray(true_cfg.get("n_bw", 2.0), dtype=np.float64).reshape(-1),
        }
        response = simulate_boucwen(time_grid, ag, m, k, c, alpha=nl["alpha"], beta=nl["beta"], gamma=nl["gamma"], n_bw=nl["n_bw"])
    data = {"time": time_grid, "input": ag, **response, "true_params": {"m": m, "k": k, "c": c, **nl}}
    floors = data_cfg.get("observed_floors", [2, 4, 6, 8, 10])
    sensor_idx = np.asarray(floors, dtype=np.int64) - 1
    sensor_idx = sensor_idx[(sensor_idx >= 0) & (sensor_idx < dof)]
    if sensor_idx.size == 0:
        sensor_idx = np.arange(dof)
    clean_obs = data["abs_acc"][:, sensor_idx]
    clean_disp = data["disp"][:, sensor_idx]
    noise_cfg = data_cfg.get("noise", {"type": "gaussian", "level": 0.02})
    seed = int(data_cfg.get("seed", DEFAULT_SEED))
    if bool(noise_cfg.get("legacy_base_order", False)):
        noisy_abs, noise_info = add_legacy_base_abs_acc_noise(data, sensor_idx, noise_cfg, seed)
        noisy_disp, disp_noise_info = add_noise_with_info(clean_disp, noise_cfg, seed + 104729)
    else:
        noisy_abs, noise_info = add_noise_with_info(clean_obs, noise_cfg, seed)
        noisy_disp, disp_noise_info = add_noise_with_info(clean_disp, noise_cfg, seed + 104729)
    noisy = {
        "abs_acc": noisy_abs,
        "disp": noisy_disp,
        "clean_abs_acc": clean_obs,
        "clean_disp": clean_disp,
        "noise_info": noise_info,
        "disp_noise_info": disp_noise_info,
    }
    return data, noisy, sensor_idx
