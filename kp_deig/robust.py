"""Adaptive maximum-correntropy innovation weighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass
class RobustConfig:
    enabled: bool = False
    mode: str = "weighted_innovation"
    adaptive_bandwidth: bool = True
    sigma_min: float = 2.0
    sigma_max: float = 15.0
    fixed_point_iters: int = 1
    detach_weights: bool = True
    min_weight: float = 1.0e-4
    c_sigma: float = 4.0
    delta: float = 1.0e-6

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, object] | None) -> "RobustConfig":
        if cfg is None:
            return cls()
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            mode=str(cfg.get("mode", "weighted_innovation")),
            adaptive_bandwidth=bool(cfg.get("adaptive_bandwidth", True)),
            sigma_min=float(cfg.get("sigma_min", 2.0)),
            sigma_max=float(cfg.get("sigma_max", 15.0)),
            fixed_point_iters=int(cfg.get("fixed_point_iters", 1)),
            detach_weights=bool(cfg.get("detach_weights", True)),
            min_weight=float(cfg.get("min_weight", 1.0e-4)),
            c_sigma=float(cfg.get("c_sigma", 4.0)),
            delta=float(cfg.get("delta", 1.0e-6)),
        )


def whiten_innovation(nu: torch.Tensor, s_mat: torch.Tensor) -> torch.Tensor:
    chol = torch.linalg.cholesky(s_mat)
    return torch.linalg.solve_triangular(chol, nu.reshape(-1, 1), upper=False).reshape(-1)


def adaptive_sigma(e_white: torch.Tensor, cfg: RobustConfig) -> torch.Tensor:
    if not cfg.adaptive_bandwidth:
        return torch.full_like(e_white, float(cfg.sigma_max))
    e2 = e_white * e_white
    lam = 1.0 - torch.exp(-float(cfg.c_sigma) / (e2 + float(cfg.delta)))
    sigma = torch.clamp(lam * float(cfg.sigma_max), min=float(cfg.sigma_min), max=float(cfg.sigma_max))
    return sigma


def correntropy_weights(e_white: torch.Tensor, cfg: RobustConfig) -> tuple[torch.Tensor, torch.Tensor]:
    sigma = adaptive_sigma(e_white, cfg)
    weights = torch.exp(-(e_white * e_white) / (2.0 * sigma * sigma))
    weights = torch.clamp(weights, min=float(cfg.min_weight), max=1.0)
    if cfg.detach_weights:
        return weights.detach(), sigma.detach()
    return weights, sigma


def correntropy_loss_from_whitened(e_white: torch.Tensor, cfg: RobustConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weights, sigma = correntropy_weights(e_white, cfg)
    return torch.sum(weights * e_white * e_white), weights, sigma


def robust_observation_covariance(
    nu: torch.Tensor,
    s_mat: torch.Tensor,
    r_mat: torch.Tensor,
    cfg: RobustConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e_white = whiten_innovation(nu, s_mat)
    weights, sigma = correntropy_weights(e_white, cfg)
    chol_r = torch.linalg.cholesky(r_mat)
    scale = torch.diag(1.0 / torch.clamp(weights, min=float(cfg.min_weight)))
    r_eff = chol_r @ scale @ chol_r.T
    return r_eff, weights, sigma
