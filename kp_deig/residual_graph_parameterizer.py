"""Residual shallow graph parameterizer for improved Chapter 6 diagnostics."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch

from .parameters import NonlinearParameterMixin, inverse_nonlinear_raw, map_nonlinear_raw


def _sensor_distance_features(dof: int, sensor_idx: np.ndarray) -> np.ndarray:
    sensors = np.asarray(sensor_idx, dtype=int).reshape(-1)
    floors = np.arange(dof)
    if sensors.size == 0:
        return np.ones((dof,), dtype=np.float64)
    dist = np.min(np.abs(floors[:, None] - sensors[None, :]), axis=1)
    return dist.astype(np.float64) / max(1, dof - 1)


def build_residual_graph_features(
    y: torch.Tensor,
    sensor_idx: np.ndarray,
    initial_params: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Build non-oracle node/edge features from observed response and init params."""

    sensor_idx = np.asarray(sensor_idx, dtype=int).reshape(-1)
    m0 = np.asarray(initial_params["m"], dtype=np.float64).reshape(-1)
    k0 = np.asarray(initial_params["k"], dtype=np.float64).reshape(-1)
    c0 = np.asarray(initial_params["c"], dtype=np.float64).reshape(-1)
    dof = m0.size
    y_np = y.detach().cpu().numpy().astype(np.float64)
    obs_rms = np.sqrt(np.mean(y_np * y_np, axis=0))
    obs_mean = np.mean(y_np, axis=0)
    obs_energy = np.zeros((dof,), dtype=np.float64)
    obs_bias = np.zeros((dof,), dtype=np.float64)
    observed = np.zeros((dof,), dtype=np.float64)
    for j, idx in enumerate(sensor_idx):
        if 0 <= idx < dof:
            obs_energy[idx] = obs_rms[j]
            obs_bias[idx] = obs_mean[j]
            observed[idx] = 1.0
    # Nearest-sensor interpolation keeps features observation-derived without
    # using unobserved true responses.
    for i in range(dof):
        if observed[i] > 0.0 or sensor_idx.size == 0:
            continue
        nearest = int(np.argmin(np.abs(sensor_idx - i)))
        obs_energy[i] = obs_rms[nearest]
        obs_bias[i] = obs_mean[nearest]
    if np.max(obs_energy) > 0:
        obs_energy = obs_energy / np.max(obs_energy)
    if np.max(np.abs(obs_bias)) > 0:
        obs_bias = obs_bias / np.max(np.abs(obs_bias))
    dist = _sensor_distance_features(dof, sensor_idx)
    node_features = np.column_stack(
        [
            observed,
            dist,
            obs_energy,
            obs_bias,
            np.log(m0 / max(np.mean(m0), 1.0e-12)),
            np.linspace(0.0, 1.0, dof),
        ]
    )
    edge_rows = []
    for i in range(dof):
        left = max(0, i - 1)
        right = i
        phase_proxy = 0.0
        if observed[left] > 0.0 and observed[right] > 0.0 and sensor_idx.size > 1:
            phase_proxy = obs_bias[right] - obs_bias[left]
        edge_rows.append(
            [
                obs_energy[right] - obs_energy[left],
                phase_proxy,
                np.log(k0[i] / max(np.mean(k0), 1.0e-12)),
                np.log(c0[i] / max(np.mean(c0), 1.0e-12)),
                abs(np.log(k0[i] / max(np.mean(k0), 1.0e-12))),
                abs(np.log(c0[i] / max(np.mean(c0), 1.0e-12))),
            ]
        )
    edge_features = np.asarray(edge_rows, dtype=np.float64)
    return node_features, edge_features


class ResidualGraphParameterizer(torch.nn.Module, NonlinearParameterMixin):
    """Shallow residual graph correction: log p = log p0 + alpha tanh(delta)."""

    def __init__(
        self,
        initial_params: Mapping[str, np.ndarray],
        node_features: np.ndarray,
        edge_features: np.ndarray,
        *,
        nonlinear_cfg: Mapping[str, object],
        nonlinear_mode: str = "global",
        hidden_dim: int = 24,
        num_layers: int = 1,
        alpha_log: float = math.log(1.30),
    ) -> None:
        super().__init__()
        m0 = np.asarray(initial_params["m"], dtype=np.float64).reshape(-1)
        k0 = np.asarray(initial_params["k"], dtype=np.float64).reshape(-1)
        c0 = np.asarray(initial_params["c"], dtype=np.float64).reshape(-1)
        self.dof = int(m0.size)
        self.alpha_log = float(alpha_log)
        self.num_layers = int(max(1, min(num_layers, 2)))
        self.register_buffer("m0", torch.as_tensor(m0, dtype=torch.get_default_dtype()))
        self.register_buffer("k0", torch.as_tensor(k0, dtype=torch.get_default_dtype()))
        self.register_buffer("c0", torch.as_tensor(c0, dtype=torch.get_default_dtype()))
        self.register_buffer("node_features", torch.as_tensor(node_features, dtype=torch.get_default_dtype()))
        self.register_buffer("edge_features", torch.as_tensor(edge_features, dtype=torch.get_default_dtype()))
        adj = torch.zeros((self.dof, self.dof), dtype=torch.get_default_dtype())
        for i in range(self.dof):
            adj[i, i] = 1.0
            if i > 0:
                adj[i, i - 1] = 1.0
            if i + 1 < self.dof:
                adj[i, i + 1] = 1.0
        adj = adj / torch.clamp(torch.sum(adj, dim=1, keepdim=True), min=1.0)
        self.register_buffer("node_adj", adj)
        e_adj = torch.zeros((self.dof, self.dof), dtype=torch.get_default_dtype())
        for i in range(self.dof):
            e_adj[i, i] = 1.0
            if i > 0:
                e_adj[i, i - 1] = 1.0
            if i + 1 < self.dof:
                e_adj[i, i + 1] = 1.0
        e_adj = e_adj / torch.clamp(torch.sum(e_adj, dim=1, keepdim=True), min=1.0)
        self.register_buffer("edge_adj", e_adj)
        self.node_in = torch.nn.Linear(node_features.shape[1], hidden_dim)
        self.node_msg = torch.nn.Linear(hidden_dim, hidden_dim)
        self.edge_in = torch.nn.Linear(edge_features.shape[1], hidden_dim)
        self.edge_msg = torch.nn.Linear(hidden_dim, hidden_dim)
        self.mass_head = torch.nn.Linear(hidden_dim, 1)
        self.stiffness_head = torch.nn.Linear(hidden_dim, 1)
        self.damping_head = torch.nn.Linear(hidden_dim, 1)
        self.nonlinear_cfg = nonlinear_cfg
        self.nonlinear_mode = nonlinear_mode
        n_raw = self.dof if nonlinear_mode == "edgewise" else 1
        raw = inverse_nonlinear_raw({}, nonlinear_cfg)
        self.raw_alpha = torch.nn.Parameter(torch.full((n_raw,), raw[0], dtype=torch.get_default_dtype()))
        self.raw_beta = torch.nn.Parameter(torch.full((n_raw,), raw[1], dtype=torch.get_default_dtype()))
        self.raw_gamma = torch.nn.Parameter(torch.full((n_raw,), raw[2], dtype=torch.get_default_dtype()))
        self.raw_n = torch.nn.Parameter(torch.full((n_raw,), raw[3], dtype=torch.get_default_dtype()))
        self._last_node_embeddings: list[torch.Tensor] = []
        self._last_edge_embeddings: list[torch.Tensor] = []

    def _propagate(self, features: torch.Tensor, in_layer: torch.nn.Linear, msg_layer: torch.nn.Linear, adj: torch.Tensor, store: list[torch.Tensor]) -> torch.Tensor:
        h = torch.relu(in_layer(features))
        store.clear()
        store.append(h)
        for _ in range(self.num_layers):
            h = h + torch.relu(msg_layer(adj @ h))
            store.append(h)
        return h

    def values(self) -> dict[str, torch.Tensor]:
        node_h = self._propagate(self.node_features, self.node_in, self.node_msg, self.node_adj, self._last_node_embeddings)
        edge_h = self._propagate(self.edge_features, self.edge_in, self.edge_msg, self.edge_adj, self._last_edge_embeddings)
        log_m = torch.log(self.m0) + self.alpha_log * torch.tanh(self.mass_head(node_h).reshape(-1))
        log_k = torch.log(self.k0) + self.alpha_log * torch.tanh(self.stiffness_head(edge_h).reshape(-1))
        log_c = torch.log(self.c0) + self.alpha_log * torch.tanh(self.damping_head(edge_h).reshape(-1))
        out = {"m": torch.exp(log_m), "k": torch.exp(log_k), "c": torch.exp(log_c)}
        out.update(map_nonlinear_raw(self.raw_alpha, self.raw_beta, self.raw_gamma, self.raw_n, self.nonlinear_cfg))
        return out

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        vals = self.values()
        return {
            "mass": torch.log(vals["m"].clamp(min=1.0e-12) / self.m0.clamp(min=1.0e-12)),
            "stiffness": torch.log(vals["k"].clamp(min=1.0e-12) / self.k0.clamp(min=1.0e-12)),
            "damping": torch.log(vals["c"].clamp(min=1.0e-12) / self.c0.clamp(min=1.0e-12)),
        }

    def nonlinear_values(self) -> dict[str, torch.Tensor]:
        return map_nonlinear_raw(self.raw_alpha, self.raw_beta, self.raw_gamma, self.raw_n, self.nonlinear_cfg)

    def embedding_diagnostics(self) -> list[dict[str, float | str | int]]:
        # Ensure embeddings are populated.
        _ = self.values()
        rows: list[dict[str, float | str | int]] = []
        for kind, tensors in [("node", self._last_node_embeddings), ("edge", self._last_edge_embeddings)]:
            for layer, tensor in enumerate(tensors):
                arr = tensor.detach()
                var = float(torch.mean(torch.var(arr, dim=0, unbiased=False)).cpu())
                sims = []
                for i in range(arr.shape[0] - 1):
                    a = arr[i]
                    b = arr[i + 1]
                    denom = torch.linalg.norm(a) * torch.linalg.norm(b)
                    if float(denom.detach().cpu()) > 1.0e-12:
                        sims.append(float(torch.dot(a, b).detach().cpu() / denom.detach().cpu()))
                mean_sim = float(np.mean(sims)) if sims else float("nan")
                rows.append(
                    {
                        "embedding_type": kind,
                        "layer": layer,
                        "feature_variance_mean": var,
                        "adjacent_cosine_mean": mean_sim,
                        "oversmoothing_flag": bool(var < 1.0e-6 or (np.isfinite(mean_sim) and mean_sim > 0.995)),
                    }
                )
        return rows
