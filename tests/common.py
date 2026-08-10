from __future__ import annotations

import numpy as np
import torch

from kp_deig.parameters import DirectStructuralIdentifier


def small_config(model_type: str = "linear") -> dict:
    dof = 3
    return {
        "data": {
            "dof": dof,
            "duration": 0.12,
            "dt": 0.01,
            "observed_floors": [1, 2],
            "seed": 123,
            "noise": {"type": "gaussian", "level": 0.01},
        },
        "dynamics": {
            "model_type": model_type,
            "integrator": "exact" if model_type == "linear" else "rk4",
            "hysteresis_parameter_mode": "global",
            "eps": 1.0e-8,
        },
        "nonlinear_parameters": {
            "alpha_min": 0.02,
            "alpha_max": 0.30,
            "alpha_ref": 0.10,
            "beta_ref": 0.50,
            "gamma_ref": 0.50,
            "n_ref": 2.0,
            "beta_log_scale": 2.0,
            "gamma_log_scale": 2.0,
        },
        "true_parameters": {
            "m": [1.0e3] * dof,
            "k": [2.0e6] * dof,
            "c": [1.0e4] * dof,
            "alpha": 0.12,
            "beta": 0.55,
            "gamma": 0.45,
            "n_bw": 2.0,
        },
        "initial_parameters": {
            "m": [1.0e3] * dof,
            "k": [2.0e6] * dof,
            "c": [1.0e4] * dof,
        },
        "filter": {
            "type": "auto",
            "jacobian_backend": "torch_func",
            "covariance_jitter": 1.0e-8,
            "q_ag": 0.05,
            "q_u": 1.0e-11,
            "q_v": 1.0e-7,
            "q_z": 1.0e-7,
            "r_scale": 1.0,
        },
        "robust_filter": {"enabled": False, "mode": "weighted_innovation"},
        "training": {
            "innovation_loss": "nis",
            "prior_weight": 0.0,
            "window_length": 8,
            "burn_in": 2,
        },
    }


def direct_identifier(dof: int = 3) -> DirectStructuralIdentifier:
    values = np.full(dof, 1.0)
    return DirectStructuralIdentifier(
        1.0e3 * values,
        2.0e6 * values,
        1.0e4 * values,
        nonlinear_init={"alpha": 0.12, "beta": 0.55, "gamma": 0.45, "n_bw": 2.0},
        nonlinear_mode="global",
        nonlinear_cfg=small_config("bouc_wen")["nonlinear_parameters"],
    )


def tensor_params(dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    return {
        "m": torch.full((2,), 1.0e3, dtype=dtype),
        "k": torch.full((2,), 2.0e6, dtype=dtype),
        "c": torch.full((2,), 1.0e4, dtype=dtype),
        "alpha": torch.tensor([0.12], dtype=dtype),
        "beta": torch.tensor([0.55], dtype=dtype),
        "gamma": torch.tensor([0.45], dtype=dtype),
        "n_bw": torch.tensor([2.0], dtype=dtype),
    }
