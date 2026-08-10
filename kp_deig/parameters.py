"""Graph/direct structural parameter identifiers with optional Bouc-Wen heads."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch

from .graph_transformer import DirectParameterIdentifier, GraphTransformerConfig, TypedNodeEdgeGraphTransformer


DEFAULT_DTYPE = torch.float32


def _cfg_get(cfg: Mapping[str, object], key: str, default):
    return cfg.get(key, default) if isinstance(cfg, Mapping) else default


def _atanh_clamped(x: float) -> float:
    x = max(min(float(x), 0.999999), -0.999999)
    return 0.5 * math.log((1.0 + x) / (1.0 - x))


def _inverse_softplus(y: float) -> float:
    y = max(float(y), 1.0e-8)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def map_nonlinear_raw(
    raw_alpha: torch.Tensor,
    raw_beta: torch.Tensor,
    raw_gamma: torch.Tensor,
    raw_n: torch.Tensor,
    cfg: Mapping[str, object],
) -> dict[str, torch.Tensor]:
    alpha_min = float(_cfg_get(cfg, "alpha_min", 0.02))
    alpha_max = float(_cfg_get(cfg, "alpha_max", 0.30))
    beta_ref = float(_cfg_get(cfg, "beta_ref", 0.5))
    gamma_ref = float(_cfg_get(cfg, "gamma_ref", 0.5))
    n_ref = float(_cfg_get(cfg, "n_ref", 2.0))
    beta_log_scale = float(_cfg_get(cfg, "beta_log_scale", 2.0))
    gamma_log_scale = float(_cfg_get(cfg, "gamma_log_scale", 2.0))
    alpha = alpha_min + (alpha_max - alpha_min) * torch.sigmoid(raw_alpha)
    beta = beta_ref * torch.exp(beta_log_scale * torch.tanh(raw_beta))
    if bool(_cfg_get(cfg, "tie_beta_gamma", False)):
        gamma = beta
    else:
        gamma = gamma_ref * torch.exp(gamma_log_scale * torch.tanh(raw_gamma))
    if bool(_cfg_get(cfg, "fix_n_bw", False)):
        n_bw = torch.full_like(raw_n, n_ref)
    else:
        n_bw = 1.0 + torch.nn.functional.softplus(raw_n)
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "n_bw": n_bw}


def inverse_nonlinear_raw(values: Mapping[str, float], cfg: Mapping[str, object]) -> tuple[float, float, float, float]:
    alpha_min = float(_cfg_get(cfg, "alpha_min", 0.02))
    alpha_max = float(_cfg_get(cfg, "alpha_max", 0.30))
    beta_ref = float(_cfg_get(cfg, "beta_ref", 0.5))
    gamma_ref = float(_cfg_get(cfg, "gamma_ref", 0.5))
    beta_log_scale = float(_cfg_get(cfg, "beta_log_scale", 2.0))
    gamma_log_scale = float(_cfg_get(cfg, "gamma_log_scale", 2.0))

    alpha = float(values.get("alpha", _cfg_get(cfg, "alpha_ref", 0.10)))
    alpha_unit = (alpha - alpha_min) / max(alpha_max - alpha_min, 1.0e-12)
    alpha_unit = max(min(alpha_unit, 1.0 - 1.0e-6), 1.0e-6)
    raw_alpha = math.log(alpha_unit / (1.0 - alpha_unit))

    beta = max(float(values.get("beta", beta_ref)), 1.0e-12)
    gamma = max(float(values.get("gamma", gamma_ref)), 1.0e-12)
    raw_beta = _atanh_clamped(math.log(beta / beta_ref) / max(beta_log_scale, 1.0e-12))
    raw_gamma = _atanh_clamped(math.log(gamma / gamma_ref) / max(gamma_log_scale, 1.0e-12))

    n_bw = max(float(values.get("n_bw", _cfg_get(cfg, "n_ref", 2.0))), 1.0 + 1.0e-8)
    raw_n = _inverse_softplus(n_bw - 1.0)
    return raw_alpha, raw_beta, raw_gamma, raw_n


class NonlinearParameterMixin:
    nonlinear_cfg: Mapping[str, object]
    nonlinear_mode: str
    raw_alpha: torch.nn.Parameter
    raw_beta: torch.nn.Parameter
    raw_gamma: torch.nn.Parameter
    raw_n: torch.nn.Parameter

    def nonlinear_values(self) -> dict[str, torch.Tensor]:
        return map_nonlinear_raw(self.raw_alpha, self.raw_beta, self.raw_gamma, self.raw_n, self.nonlinear_cfg)

    def nonlinear_prior(self) -> torch.Tensor:
        vals = self.nonlinear_values()
        refs = {
            "alpha": float(_cfg_get(self.nonlinear_cfg, "alpha_ref", 0.10)),
            "beta": float(_cfg_get(self.nonlinear_cfg, "beta_ref", 0.5)),
            "gamma": float(_cfg_get(self.nonlinear_cfg, "gamma_ref", 0.5)),
            "n_bw": float(_cfg_get(self.nonlinear_cfg, "n_ref", 2.0)),
        }
        terms = []
        for key, ref in refs.items():
            value = vals[key]
            ref_tensor = torch.as_tensor(ref, dtype=value.dtype, device=value.device)
            terms.append(torch.mean(torch.log(value.clamp(min=1.0e-12) / ref_tensor.clamp(min=1.0e-12)) ** 2))
        return torch.mean(torch.stack(terms))


class GraphStructuralIdentifier(torch.nn.Module, NonlinearParameterMixin):
    """Existing graph M/K/C generator plus lightweight Bouc-Wen heads."""

    def __init__(
        self,
        *,
        use_graph: bool,
        nonlinear_mode: str,
        nonlinear_cfg: Mapping[str, object],
        response_feature_dim: int = 0,
        m_init: np.ndarray | None = None,
        k_init: np.ndarray | None = None,
        c_init: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if m_init is None or k_init is None or c_init is None:
            raise ValueError("m_init, k_init, and c_init must be supplied")
        m_init = np.asarray(m_init, dtype=np.float64)
        k_init = np.asarray(k_init, dtype=np.float64)
        c_init = np.asarray(c_init, dtype=np.float64)
        if not (m_init.size == k_init.size == c_init.size):
            raise ValueError("m_init, k_init, and c_init must have equal lengths")
        config = GraphTransformerConfig(
            hidden_dim=48 if use_graph else 16,
            num_layers=2,
            num_heads=4,
            dropout=0.0,
            response_feature_dim=int(response_feature_dim),
            mass_log_bound=math.log(1.35),
            stiffness_log_bound=math.log(1.60),
            damping_log_bound=math.log(1.60),
            train_mass=True,
            train_stiffness=True,
            train_damping=True,
            direct_parameter_scale=1.0,
            transformer_correction_scale=0.20,
            use_physics_adjacency=True,
            use_modal_adjacency=False,
        )
        cls = TypedNodeEdgeGraphTransformer if use_graph else DirectParameterIdentifier
        self.mck_identifier = cls(m_init, k_init, c_init, config=config)
        self.nonlinear_cfg = nonlinear_cfg
        self.nonlinear_mode = nonlinear_mode
        n_raw = m_init.size if nonlinear_mode == "edgewise" else 1
        raw = inverse_nonlinear_raw({}, nonlinear_cfg)
        self.raw_alpha = torch.nn.Parameter(torch.full((n_raw,), raw[0], dtype=DEFAULT_DTYPE))
        self.raw_beta = torch.nn.Parameter(torch.full((n_raw,), raw[1], dtype=DEFAULT_DTYPE))
        self.raw_gamma = torch.nn.Parameter(torch.full((n_raw,), raw[2], dtype=DEFAULT_DTYPE))
        self.raw_n = torch.nn.Parameter(torch.full((n_raw,), raw[3], dtype=DEFAULT_DTYPE))

    def values(self) -> dict[str, torch.Tensor]:
        m, k, c = self.mck_identifier.values()
        out = {"m": m, "k": k, "c": c}
        out.update(self.nonlinear_values())
        return out

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        return self.mck_identifier.current_log_scales()

    def set_response_features(self, response_features) -> None:
        if hasattr(self.mck_identifier, "set_response_features"):
            self.mck_identifier.set_response_features(response_features)


class DirectStructuralIdentifier(torch.nn.Module, NonlinearParameterMixin):
    """Low-dimensional M/K/C/Bouc-Wen identifier used by full-time L-BFGS."""

    def __init__(
        self,
        m_init: np.ndarray,
        k_init: np.ndarray,
        c_init: np.ndarray,
        *,
        nonlinear_init: Mapping[str, float] | None = None,
        nonlinear_mode: str = "global",
        nonlinear_cfg: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        nonlinear_cfg = nonlinear_cfg or {}
        self.nonlinear_cfg = nonlinear_cfg
        self.nonlinear_mode = nonlinear_mode
        mass_ref = np.asarray(m_init, dtype=np.float64)
        stiffness_ref = np.asarray(k_init, dtype=np.float64)
        damping_ref = np.asarray(c_init, dtype=np.float64)
        self.register_buffer("mass0", torch.as_tensor(mass_ref, dtype=DEFAULT_DTYPE))
        self.register_buffer("stiffness0", torch.as_tensor(stiffness_ref, dtype=DEFAULT_DTYPE))
        self.register_buffer("damping0", torch.as_tensor(damping_ref, dtype=DEFAULT_DTYPE))
        self.log_mass = torch.nn.Parameter(
            torch.log(torch.as_tensor(m_init, dtype=DEFAULT_DTYPE) / self.mass0).clamp(-math.log(1.35), math.log(1.35))
        )
        self.log_stiffness = torch.nn.Parameter(
            torch.log(torch.as_tensor(k_init, dtype=DEFAULT_DTYPE) / self.stiffness0).clamp(-math.log(1.60), math.log(1.60))
        )
        self.log_damping = torch.nn.Parameter(
            torch.log(torch.as_tensor(c_init, dtype=DEFAULT_DTYPE) / self.damping0).clamp(-math.log(1.60), math.log(1.60))
        )
        n_raw = len(m_init) if nonlinear_mode == "edgewise" else 1
        raw = inverse_nonlinear_raw(nonlinear_init or {}, nonlinear_cfg)
        self.raw_alpha = torch.nn.Parameter(torch.full((n_raw,), raw[0], dtype=DEFAULT_DTYPE))
        self.raw_beta = torch.nn.Parameter(torch.full((n_raw,), raw[1], dtype=DEFAULT_DTYPE))
        self.raw_gamma = torch.nn.Parameter(torch.full((n_raw,), raw[2], dtype=DEFAULT_DTYPE))
        self.raw_n = torch.nn.Parameter(torch.full((n_raw,), raw[3], dtype=DEFAULT_DTYPE))

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        return {
            "mass": self.log_mass.clamp(-math.log(1.35), math.log(1.35)),
            "stiffness": self.log_stiffness.clamp(-math.log(1.60), math.log(1.60)),
            "damping": self.log_damping.clamp(-math.log(1.60), math.log(1.60)),
        }

    def values(self) -> dict[str, torch.Tensor]:
        logs = self.current_log_scales()
        out = {
            "m": self.mass0 * torch.exp(logs["mass"]),
            "k": self.stiffness0 * torch.exp(logs["stiffness"]),
            "c": self.damping0 * torch.exp(logs["damping"]),
        }
        out.update(self.nonlinear_values())
        return out


class FixedStructuralIdentifier(torch.nn.Module):
    """Non-trainable identifier for oracle validation only."""

    def __init__(
        self,
        m: np.ndarray,
        k: np.ndarray,
        c: np.ndarray,
        *,
        alpha: float | np.ndarray = 0.12,
        beta: float | np.ndarray = 0.55,
        gamma: float | np.ndarray = 0.45,
        n_bw: float | np.ndarray = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("m_value", torch.as_tensor(m, dtype=DEFAULT_DTYPE).reshape(-1))
        self.register_buffer("k_value", torch.as_tensor(k, dtype=DEFAULT_DTYPE).reshape(-1))
        self.register_buffer("c_value", torch.as_tensor(c, dtype=DEFAULT_DTYPE).reshape(-1))
        self.register_buffer("alpha_value", torch.as_tensor(alpha, dtype=DEFAULT_DTYPE).reshape(-1))
        self.register_buffer("beta_value", torch.as_tensor(beta, dtype=DEFAULT_DTYPE).reshape(-1))
        self.register_buffer("gamma_value", torch.as_tensor(gamma, dtype=DEFAULT_DTYPE).reshape(-1))
        self.register_buffer("n_bw_value", torch.as_tensor(n_bw, dtype=DEFAULT_DTYPE).reshape(-1))

    def values(self) -> dict[str, torch.Tensor]:
        return {
            "m": self.m_value,
            "k": self.k_value,
            "c": self.c_value,
            "alpha": self.alpha_value,
            "beta": self.beta_value,
            "gamma": self.gamma_value,
            "n_bw": self.n_bw_value,
        }

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        return {}


def apply_parameter_freeze(
    identifier: torch.nn.Module,
    *,
    train_m: bool = True,
    train_k: bool = True,
    train_c: bool = True,
    train_boucwen: bool = True,
) -> None:
    """Freeze selected low-dimensional parameter groups in-place."""

    if hasattr(identifier, "log_mass"):
        identifier.log_mass.requires_grad_(bool(train_m))
    if hasattr(identifier, "log_stiffness"):
        identifier.log_stiffness.requires_grad_(bool(train_k))
    if hasattr(identifier, "log_damping"):
        identifier.log_damping.requires_grad_(bool(train_c))
    for name in ("raw_alpha", "raw_beta", "raw_gamma", "raw_n"):
        if hasattr(identifier, name):
            getattr(identifier, name).requires_grad_(bool(train_boucwen))


def current_parameter_numpy(identifier: torch.nn.Module) -> dict[str, np.ndarray]:
    with torch.no_grad():
        vals = identifier.values()
    return {key: value.detach().cpu().numpy().copy() for key, value in vals.items()}


def make_graph_identifier(config: Mapping[str, object], *, use_graph: bool = True) -> GraphStructuralIdentifier:
    dyn_cfg = config.get("dynamics", {}) if isinstance(config, Mapping) else {}
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    nonlinear_mode = str(dyn_cfg.get("hysteresis_parameter_mode", "global"))
    nonlinear_cfg = config.get("nonlinear_parameters", {}) if isinstance(config, Mapping) else {}
    init_cfg = config.get("initial_parameters", {}) if isinstance(config, Mapping) else {}
    response_feature_dim = int(train_cfg.get("response_feature_dim", 0))
    return GraphStructuralIdentifier(
        use_graph=use_graph,
        nonlinear_mode=nonlinear_mode,
        nonlinear_cfg=nonlinear_cfg,
        response_feature_dim=response_feature_dim,
        m_init=np.asarray(init_cfg["m"], dtype=np.float64) if "m" in init_cfg else None,
        k_init=np.asarray(init_cfg["k"], dtype=np.float64) if "k" in init_cfg else None,
        c_init=np.asarray(init_cfg["c"], dtype=np.float64) if "c" in init_cfg else None,
    )


def make_direct_from_identifier(identifier: torch.nn.Module, config: Mapping[str, object]) -> DirectStructuralIdentifier:
    vals = current_parameter_numpy(identifier)
    nonlinear_init = {
        "alpha": float(np.mean(vals.get("alpha", np.array([0.10])))),
        "beta": float(np.mean(vals.get("beta", np.array([0.5])))),
        "gamma": float(np.mean(vals.get("gamma", np.array([0.5])))),
        "n_bw": float(np.mean(vals.get("n_bw", np.array([2.0])))),
    }
    dyn_cfg = config.get("dynamics", {}) if isinstance(config, Mapping) else {}
    nonlinear_cfg = config.get("nonlinear_parameters", {}) if isinstance(config, Mapping) else {}
    return DirectStructuralIdentifier(
        vals["m"],
        vals["k"],
        vals["c"],
        nonlinear_init=nonlinear_init,
        nonlinear_mode=str(dyn_cfg.get("hysteresis_parameter_mode", "global")),
        nonlinear_cfg=nonlinear_cfg,
    )


def _story_matrix_torch(values: torch.Tensor) -> torch.Tensor:
    n = int(values.numel())
    b_mat = torch.zeros((n, n), dtype=values.dtype, device=values.device)
    b_mat[0, 0] = 1.0
    if n > 1:
        idx = torch.arange(1, n, device=values.device)
        b_mat[idx, idx - 1] = -1.0
        b_mat[idx, idx] = 1.0
    return b_mat.T @ (values.reshape(-1, 1) * b_mat)


def legacy_edge_prior_loss(identifier: torch.nn.Module, config: Mapping[str, object]) -> torch.Tensor:
    """Legacy edge-MCK prior used by yesterday's windowed scripts.

    This mode intentionally reproduces the strong total-mass, modal and
    value-smoothness prior from the standalone scripts. It is kept as an
    explicit diagnostic option because it uses reference-level prior
    information that is much stronger than the default Chapter 6 prior.
    """

    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    param_prior_weight = float(train_cfg.get("legacy_param_prior_weight", 5.0e-4))
    scale = max(param_prior_weight, 1.0e-12)
    terms = []
    logs = identifier.current_log_scales()
    smooth_weight = float(train_cfg.get("legacy_smooth_weight", 2.0e-3))
    if "mass" in logs:
        terms.append(torch.mean((logs["mass"] / 0.25) ** 2))
        if logs["mass"].numel() > 1:
            terms.append(smooth_weight / scale * torch.mean((logs["mass"][1:] - logs["mass"][:-1]) ** 2))
    if "stiffness" in logs:
        terms.append(torch.mean((logs["stiffness"] / 0.35) ** 2))
        if logs["stiffness"].numel() > 1:
            terms.append(smooth_weight / scale * torch.mean((logs["stiffness"][1:] - logs["stiffness"][:-1]) ** 2))
    if "damping" in logs:
        terms.append(torch.mean((logs["damping"] / 0.35) ** 2))
        if logs["damping"].numel() > 1:
            terms.append(smooth_weight / scale * torch.mean((logs["damping"][1:] - logs["damping"][:-1]) ** 2))

    vals = identifier.values()
    mass_values = vals["m"].reshape(-1)
    stiffness_values = vals["k"].reshape(-1)
    damping_values = vals["c"].reshape(-1)
    total_mass_weight = float(train_cfg.get("legacy_total_mass_weight", 1.0))
    if total_mass_weight > 0.0:
        if "legacy_total_mass_target" in train_cfg:
            total_mass_target = torch.as_tensor(
                train_cfg["legacy_total_mass_target"],
                dtype=mass_values.dtype,
                device=mass_values.device,
            )
        else:
            true_cfg = config.get("true_parameters", {}) if isinstance(config, Mapping) else {}
            true_m = torch.as_tensor(true_cfg.get("m", mass_values.detach()), dtype=mass_values.dtype, device=mass_values.device)
            total_mass_target = torch.sum(true_m)
        terms.append(total_mass_weight / scale * ((torch.sum(mass_values) - total_mass_target) / total_mass_target.clamp(min=1.0e-12)) ** 2)

    value_smooth_weight = float(train_cfg.get("legacy_value_smooth_weight", 1.0))
    if value_smooth_weight > 0.0 and mass_values.numel() > 1:
        log_mass_value = torch.log(mass_values.clamp(min=1.0e-12))
        log_stiffness_value = torch.log(stiffness_values.clamp(min=1.0e-12))
        log_damping_value = torch.log(damping_values.clamp(min=1.0e-12))
        value_smooth = (
            torch.mean((log_mass_value[1:] - log_mass_value[:-1]) ** 2)
            + torch.mean((log_stiffness_value[1:] - log_stiffness_value[:-1]) ** 2)
            + torch.mean((log_damping_value[1:] - log_damping_value[:-1]) ** 2)
        )
        terms.append(value_smooth_weight / scale * value_smooth)

    modal_weight = float(train_cfg.get("legacy_modal_weight", 1.0))
    if modal_weight > 0.0:
        mass = torch.diag(mass_values)
        stiffness = _story_matrix_torch(stiffness_values)
        eigvals = torch.linalg.eigvals(torch.linalg.solve(mass, stiffness)).real
        eigvals = torch.sort(torch.clamp(eigvals, min=1.0e-10)).values
        if "legacy_modal_omega_target" in train_cfg:
            omega_target = torch.as_tensor(
                train_cfg["legacy_modal_omega_target"],
                dtype=mass_values.dtype,
                device=mass_values.device,
            ).reshape(-1)
        else:
            true_cfg = config.get("true_parameters", {}) if isinstance(config, Mapping) else {}
            true_m = torch.as_tensor(true_cfg.get("m", mass_values.detach()), dtype=mass_values.dtype, device=mass_values.device)
            true_k = torch.as_tensor(true_cfg.get("k", stiffness_values.detach()), dtype=stiffness_values.dtype, device=stiffness_values.device)
            true_mass = torch.diag(true_m.reshape(-1).to(dtype=mass_values.dtype, device=mass_values.device))
            true_stiffness = _story_matrix_torch(true_k.reshape(-1).to(dtype=stiffness_values.dtype, device=stiffness_values.device))
            true_eigvals = torch.linalg.eigvals(torch.linalg.solve(true_mass, true_stiffness)).real
            true_eigvals = torch.sort(torch.clamp(true_eigvals, min=1.0e-10)).values
            omega_target = torch.sqrt(true_eigvals)
        count = min(3, eigvals.numel(), omega_target.numel())
        omega = torch.sqrt(eigvals[:count])
        omega_target = omega_target[:count].detach()
        modal = torch.mean((torch.log(omega / omega_target.clamp(min=1.0e-12))) ** 2)
        terms.append(modal_weight / scale * modal)

    if hasattr(identifier, "nonlinear_prior"):
        terms.append(float(train_cfg.get("nonlinear_prior_scale", 1.0)) * identifier.nonlinear_prior())
    return torch.sum(torch.stack([term.reshape(()) for term in terms]))


def structural_prior_loss(identifier: torch.nn.Module, config: Mapping[str, object]) -> torch.Tensor:
    train_cfg = config.get("training", {}) if isinstance(config, Mapping) else {}
    if str(train_cfg.get("prior_mode", "default")) == "legacy_edge":
        return legacy_edge_prior_loss(identifier, config)
    terms = []
    logs = identifier.current_log_scales()
    if "mass" in logs:
        terms.append(torch.mean((logs["mass"] / 0.25) ** 2))
        if logs["mass"].numel() > 1:
            terms.append(float(train_cfg.get("smooth_prior_scale", 0.1)) * torch.mean((logs["mass"][1:] - logs["mass"][:-1]) ** 2))
    if "stiffness" in logs:
        terms.append(torch.mean((logs["stiffness"] / 0.35) ** 2))
        if logs["stiffness"].numel() > 1:
            terms.append(
                float(train_cfg.get("smooth_prior_scale", 0.1)) * torch.mean((logs["stiffness"][1:] - logs["stiffness"][:-1]) ** 2)
            )
    if "damping" in logs:
        terms.append(torch.mean((logs["damping"] / 0.35) ** 2))
        if logs["damping"].numel() > 1:
            terms.append(float(train_cfg.get("smooth_prior_scale", 0.1)) * torch.mean((logs["damping"][1:] - logs["damping"][:-1]) ** 2))
    if hasattr(identifier, "nonlinear_prior"):
        terms.append(float(train_cfg.get("nonlinear_prior_scale", 1.0)) * identifier.nonlinear_prior())
    if not terms:
        vals = identifier.values()
        return torch.zeros((), dtype=vals["m"].dtype, device=vals["m"].device)
    return torch.mean(torch.stack([term.reshape(()) for term in terms]))
