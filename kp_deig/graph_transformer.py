"""Graph-Transformer parameterization for structural inverse problems.

The module maps a structural graph and optional response descriptors to
positive physical parameters. It is intentionally implemented with plain
PyTorch so it has no PyG/DGL dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class GraphTransformerConfig:
    hidden_dim: int = 64
    num_layers: int = 3
    num_heads: int = 4
    dropout: float = 0.0
    response_feature_dim: int = 0
    max_distance: int = 8
    mass_log_bound: float = math.log(1.50)
    stiffness_log_bound: float = math.log(2.00)
    damping_log_bound: float = math.log(2.00)
    train_mass: bool = False
    train_stiffness: bool = True
    train_damping: bool = True
    direct_parameter_scale: float = 1.0
    transformer_correction_scale: float = 0.25
    use_physics_adjacency: bool = True
    use_modal_adjacency: bool = True
    topology_adjacency_weight: float = 1.0
    physics_adjacency_weight: float = 1.0
    modal_adjacency_weight: float = 1.0


def build_shear_incidence(n_dof: int, *, dtype=None, device=None) -> torch.Tensor:
    """Return the story-drift incidence matrix for an n-DOF shear building."""
    incidence = torch.zeros((n_dof, n_dof), dtype=dtype, device=device)
    incidence[0, 0] = 1.0
    for edge in range(1, n_dof):
        incidence[edge, edge - 1] = -1.0
        incidence[edge, edge] = 1.0
    return incidence


def build_incidence_matrix(n_dof: int, *, dtype=None, device=None) -> torch.Tensor:
    """Alias with the notation used in the free-M/K/C unknown-input workflow."""
    return build_shear_incidence(n_dof, dtype=dtype, device=device)


def _as_1d_tensor(values, *, dtype=None, device=None) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=dtype, device=device)
    return tensor.reshape(-1)


def _standardize(values: torch.Tensor) -> torch.Tensor:
    values = values.reshape(-1)
    return (values - values.mean()) / values.std(unbiased=False).clamp(min=1e-8)


def _pairwise_shortest_paths(adjacency: torch.Tensor, max_distance: int) -> torch.Tensor:
    """Small-graph all-pairs shortest paths used for attention bias."""
    n = adjacency.shape[0]
    dist = torch.full((n, n), max_distance, dtype=torch.long, device=adjacency.device)
    dist.fill_diagonal_(0)
    dist = torch.where(adjacency > 0, torch.ones_like(dist), dist)
    for k in range(n):
        via_k = dist[:, k].unsqueeze(1) + dist[k, :].unsqueeze(0)
        dist = torch.minimum(dist, via_k)
    return dist.clamp(max=max_distance)


def _row_normalize(adjacency: torch.Tensor) -> torch.Tensor:
    adjacency = adjacency.clamp(min=0.0)
    degree = adjacency.sum(dim=-1).clamp(min=1.0)
    return adjacency / degree.unsqueeze(-1)


class _GraphGPSBlock(nn.Module):
    """Local message passing plus global graph attention.

    This is a compact GraphGPS-style block: real graph edges provide an
    inductive local update, while a Transformer attention branch captures
    long-range coupling between structural components.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        num_adjacency_channels: int = 1,
        adjacency_channel_weights=None,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_adjacency_channels = int(num_adjacency_channels)

        self.norm_local = nn.LayerNorm(hidden_dim)
        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.local_self = nn.Linear(hidden_dim, hidden_dim)
        self.local_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.local_channel_logits = nn.Parameter(torch.zeros(self.num_adjacency_channels))
        if adjacency_channel_weights is not None:
            weights = torch.as_tensor(adjacency_channel_weights, dtype=torch.float32).reshape(-1)
            if weights.numel() != self.num_adjacency_channels:
                raise ValueError("adjacency_channel_weights must match num_adjacency_channels")
            with torch.no_grad():
                self.local_channel_logits.copy_(torch.log(weights.clamp(min=1e-6)))
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        adjacency_norm: torch.Tensor,
        attention_bias: torch.Tensor,
    ) -> torch.Tensor:
        x_local = self.norm_local(x)
        if adjacency_norm.dim() == 2:
            local_msg = adjacency_norm @ x_local
        else:
            channel_messages = torch.einsum("cnm,mh->cnh", adjacency_norm, x_local)
            channel_weights = torch.softmax(self.local_channel_logits, dim=0).reshape(-1, 1, 1)
            local_msg = torch.sum(channel_weights * channel_messages, dim=0)
        x = x + self.dropout(F.gelu(self.local_self(x_local) + self.local_neigh(local_msg)))

        x_attn = self.norm_attn(x)
        qkv = self.qkv(x_attn).view(x.shape[0], 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scores = torch.einsum("nhd,mhd->hnm", q, k) / math.sqrt(self.head_dim)
        scores = scores + attention_bias
        attn = torch.softmax(scores, dim=-1)
        context = torch.einsum("hnm,mhd->nhd", attn, v).reshape(x.shape[0], self.hidden_dim)
        x = x + self.dropout(self.out(context))

        x = x + self.dropout(self.ffn(self.norm_ffn(x)))
        return x


class _TypedNodeEdgeBlock(nn.Module):
    """Typed M/K/C message passing following shear-building incidence paths."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
        num_node_channels: int,
        num_edge_channels: int,
        node_channel_weights=None,
        edge_channel_weights=None,
    ):
        super().__init__()
        self.norm_m = nn.LayerNorm(hidden_dim)
        self.norm_k = nn.LayerNorm(hidden_dim)
        self.norm_c = nn.LayerNorm(hidden_dim)
        self.node_channel_logits = nn.Parameter(torch.zeros(num_node_channels))
        self.edge_channel_logits = nn.Parameter(torch.zeros(num_edge_channels))
        if node_channel_weights is not None:
            weights = torch.as_tensor(node_channel_weights, dtype=torch.float32).reshape(-1)
            with torch.no_grad():
                self.node_channel_logits.copy_(torch.log(weights.clamp(min=1e-6)))
        if edge_channel_weights is not None:
            weights = torch.as_tensor(edge_channel_weights, dtype=torch.float32).reshape(-1)
            with torch.no_grad():
                self.edge_channel_logits.copy_(torch.log(weights.clamp(min=1e-6)))

        self.m_self = nn.Linear(hidden_dim, hidden_dim)
        self.m_from_m = nn.Linear(hidden_dim, hidden_dim)
        self.m_from_k = nn.Linear(hidden_dim, hidden_dim)
        self.m_from_c = nn.Linear(hidden_dim, hidden_dim)

        self.k_self = nn.Linear(hidden_dim, hidden_dim)
        self.k_from_k = nn.Linear(hidden_dim, hidden_dim)
        self.k_from_m = nn.Linear(hidden_dim, hidden_dim)
        self.k_from_c = nn.Linear(hidden_dim, hidden_dim)

        self.c_self = nn.Linear(hidden_dim, hidden_dim)
        self.c_from_c = nn.Linear(hidden_dim, hidden_dim)
        self.c_from_m = nn.Linear(hidden_dim, hidden_dim)
        self.c_from_k = nn.Linear(hidden_dim, hidden_dim)

        self.m_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.k_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.c_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def _mix_channels(self, channels: torch.Tensor, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        messages = torch.einsum("cnm,mh->cnh", channels, x)
        weights = torch.softmax(logits, dim=0).reshape(-1, 1, 1)
        return torch.sum(weights * messages, dim=0)

    def forward(
        self,
        h_m: torch.Tensor,
        h_k: torch.Tensor,
        h_c: torch.Tensor,
        node_channels: torch.Tensor,
        edge_channels: torch.Tensor,
        edge_from_node: torch.Tensor,
        node_from_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.norm_m(h_m)
        k = self.norm_k(h_k)
        c = self.norm_c(h_c)

        msg_mm = self._mix_channels(node_channels, m, self.node_channel_logits)
        msg_kk = self._mix_channels(edge_channels, k, self.edge_channel_logits)
        msg_cc = self._mix_channels(edge_channels, c, self.edge_channel_logits)
        msg_m_to_edge = edge_from_node @ m
        msg_k_to_node = node_from_edge @ k
        msg_c_to_node = node_from_edge @ c

        h_m = h_m + self.dropout(
            F.gelu(self.m_self(m) + self.m_from_m(msg_mm) + self.m_from_k(msg_k_to_node) + self.m_from_c(msg_c_to_node))
        )
        h_k = h_k + self.dropout(
            F.gelu(self.k_self(k) + self.k_from_k(msg_kk) + self.k_from_m(msg_m_to_edge) + self.k_from_c(c))
        )
        h_c = h_c + self.dropout(
            F.gelu(self.c_self(c) + self.c_from_c(msg_cc) + self.c_from_m(msg_m_to_edge) + self.c_from_k(k))
        )

        h_m = h_m + self.dropout(self.m_ffn(h_m))
        h_k = h_k + self.dropout(self.k_ffn(h_k))
        h_c = h_c + self.dropout(self.c_ffn(h_c))
        return h_m, h_k, h_c


class PhysicsGuidedGraphTransformer(nn.Module):
    """Graph Transformer that identifies M, C, and K through graph tokens.

    Tokens include floor-mass nodes and story-parameter edges. Edge tokens are
    decoded into inter-story stiffness and damping; node tokens can optionally
    decode lumped masses. The decoded positive parameters are assembled into
    shear-building matrices and can be used directly by the physics residual.
    """

    def __init__(
        self,
        mass_node_initial,
        edge_stiffness_initial,
        edge_damping_initial,
        config: GraphTransformerConfig | None = None,
    ):
        super().__init__()
        self.config = config or GraphTransformerConfig()
        dtype = torch.get_default_dtype()

        mass0 = _as_1d_tensor(mass_node_initial, dtype=dtype)
        edge_k0 = _as_1d_tensor(edge_stiffness_initial, dtype=dtype)
        edge_c0 = _as_1d_tensor(edge_damping_initial, dtype=dtype)
        if not (mass0.numel() == edge_k0.numel() == edge_c0.numel()):
            raise ValueError("This shear-building identifier expects equal node and edge counts")

        self.n_dof = int(mass0.numel())
        self.n_nodes = self.n_dof
        self.n_edges = self.n_dof
        self.n_tokens = self.n_nodes + self.n_edges

        self.register_buffer("mass0", mass0)
        self.register_buffer("edge_k0", edge_k0)
        self.register_buffer("edge_c0", edge_c0)
        self.register_buffer("incidence", build_shear_incidence(self.n_dof, dtype=dtype))

        adjacency = self._build_token_adjacency(dtype=dtype)
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("topology_adjacency", adjacency)
        self.register_buffer("physics_adjacency", self._build_physics_adjacency(dtype=dtype))
        self.register_buffer("modal_adjacency", torch.eye(self.n_tokens, dtype=dtype))
        channel_names = ["topology"]
        channel_weights = [float(self.config.topology_adjacency_weight)]
        if self.config.use_physics_adjacency:
            channel_names.append("mass_normalized_stiffness")
            channel_weights.append(float(self.config.physics_adjacency_weight))
        if self.config.use_modal_adjacency:
            channel_names.append("modal_participation")
            channel_weights.append(float(self.config.modal_adjacency_weight))
        self.adjacency_channel_names = channel_names
        self.register_buffer("adjacency_channels", torch.zeros(len(channel_names), self.n_tokens, self.n_tokens, dtype=dtype))
        self._refresh_adjacency_channels()
        distance = _pairwise_shortest_paths(adjacency, self.config.max_distance)
        self.register_buffer("distance_index", distance)

        base_dim = 7 + self.config.response_feature_dim
        self.input_encoder = nn.Sequential(
            nn.Linear(base_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.token_type_embedding = nn.Embedding(2, self.config.hidden_dim)
        self.distance_bias = nn.Embedding(self.config.max_distance + 1, self.config.num_heads)
        self.layers = nn.ModuleList(
            [
                _GraphGPSBlock(
                    self.config.hidden_dim,
                    self.config.num_heads,
                    self.config.dropout,
                    num_adjacency_channels=len(channel_names),
                    adjacency_channel_weights=channel_weights,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        self.mass_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.stiffness_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))
        self.damping_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))
        self.mass_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.stiffness_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.damping_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.register_buffer(
            "response_features",
            torch.zeros(self.n_tokens, self.config.response_feature_dim, dtype=dtype),
        )
        self._reset_output_heads()

    def _reset_output_heads(self) -> None:
        for head in (self.mass_head, self.stiffness_head, self.damping_head):
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def _build_token_adjacency(self, dtype=None) -> torch.Tensor:
        n = self.n_tokens
        adjacency = torch.eye(n, dtype=dtype)

        def node_idx(i: int) -> int:
            return i

        def edge_idx(e: int) -> int:
            return self.n_nodes + e

        for e in range(self.n_edges):
            lower_node = e - 1
            upper_node = e
            if lower_node >= 0:
                adjacency[edge_idx(e), node_idx(lower_node)] = 1.0
                adjacency[node_idx(lower_node), edge_idx(e)] = 1.0
            adjacency[edge_idx(e), node_idx(upper_node)] = 1.0
            adjacency[node_idx(upper_node), edge_idx(e)] = 1.0
            if e > 0:
                adjacency[edge_idx(e), edge_idx(e - 1)] = 1.0
                adjacency[edge_idx(e - 1), edge_idx(e)] = 1.0
        return adjacency

    def _build_physics_adjacency(self, dtype=None) -> torch.Tensor:
        adjacency = torch.eye(self.n_tokens, dtype=dtype)
        mass = self.mass0.to(dtype=dtype).clamp(min=1e-8)
        stiffness = self.edge_k0.to(dtype=dtype).clamp(min=1e-8)
        damping = self.edge_c0.to(dtype=dtype).clamp(min=1e-8)
        stiffness_strength = stiffness / stiffness.mean().clamp(min=1e-8)
        damping_strength = damping / damping.mean().clamp(min=1e-8)
        edge_strength = 0.85 * stiffness_strength + 0.15 * damping_strength

        stiffness_matrix = self.incidence.T @ (stiffness.reshape(-1, 1) * self.incidence)
        mass_norm = torch.sqrt(torch.outer(mass, mass)).clamp(min=1e-8)
        node_coupling = torch.abs(stiffness_matrix) / mass_norm
        node_coupling = node_coupling / node_coupling.max().clamp(min=1e-8)
        adjacency[: self.n_nodes, : self.n_nodes] = torch.maximum(
            adjacency[: self.n_nodes, : self.n_nodes],
            node_coupling,
        )

        def node_idx(i: int) -> int:
            return i

        def edge_idx(e: int) -> int:
            return self.n_nodes + e

        edge_strength = edge_strength / edge_strength.max().clamp(min=1e-8)
        for e in range(self.n_edges):
            lower_node = e - 1
            upper_node = e
            weight = edge_strength[e]
            if lower_node >= 0:
                adjacency[edge_idx(e), node_idx(lower_node)] = weight
                adjacency[node_idx(lower_node), edge_idx(e)] = weight
            adjacency[edge_idx(e), node_idx(upper_node)] = weight
            adjacency[node_idx(upper_node), edge_idx(e)] = weight
            if e > 0:
                edge_weight = 0.5 * (edge_strength[e] + edge_strength[e - 1])
                adjacency[edge_idx(e), edge_idx(e - 1)] = edge_weight
                adjacency[edge_idx(e - 1), edge_idx(e)] = edge_weight
        return adjacency.clamp(min=0.0)

    def _refresh_adjacency_channels(self) -> None:
        channels = [_row_normalize(self.topology_adjacency)]
        if self.config.use_physics_adjacency:
            channels.append(_row_normalize(self.physics_adjacency))
        if self.config.use_modal_adjacency:
            channels.append(_row_normalize(self.modal_adjacency))
        self.adjacency_channels.copy_(torch.stack(channels, dim=0))

    def set_modal_coupling(self, mode_shapes, modal_omega=None) -> None:
        """Build a modal-participation adjacency from mode shapes and drifts."""
        phi = torch.as_tensor(mode_shapes, dtype=self.mass0.dtype, device=self.mass0.device)
        if phi.ndim != 2 or phi.shape[0] != self.n_dof:
            raise ValueError(f"mode_shapes must have shape ({self.n_dof}, n_modes)")
        if modal_omega is None:
            weights = torch.ones(phi.shape[1], dtype=phi.dtype, device=phi.device)
        else:
            omega = torch.as_tensor(modal_omega, dtype=phi.dtype, device=phi.device).reshape(-1)
            weights = 1.0 / omega[: phi.shape[1]].clamp(min=1e-8) ** 2
        weights = weights / weights.sum().clamp(min=1e-8)

        phi = phi / torch.max(torch.abs(phi), dim=0, keepdim=True).values.clamp(min=1e-8)
        drift = self.incidence @ phi
        node_modal = (torch.abs(phi) * weights.reshape(1, -1)) @ torch.abs(phi).T
        edge_modal = (torch.abs(drift) * weights.reshape(1, -1)) @ torch.abs(drift).T
        node_edge_modal = (torch.abs(phi) * weights.reshape(1, -1)) @ torch.abs(drift).T
        node_modal = node_modal / node_modal.max().clamp(min=1e-8)
        edge_modal = edge_modal / edge_modal.max().clamp(min=1e-8)
        node_edge_modal = node_edge_modal / node_edge_modal.max().clamp(min=1e-8)

        adjacency = torch.eye(self.n_tokens, dtype=phi.dtype, device=phi.device)
        adjacency[: self.n_nodes, : self.n_nodes] = torch.maximum(
            adjacency[: self.n_nodes, : self.n_nodes],
            node_modal,
        )
        adjacency[self.n_nodes :, self.n_nodes :] = torch.maximum(
            adjacency[self.n_nodes :, self.n_nodes :],
            edge_modal,
        )
        adjacency[: self.n_nodes, self.n_nodes :] = node_edge_modal
        adjacency[self.n_nodes :, : self.n_nodes] = node_edge_modal.T
        adjacency = 0.5 * (adjacency + adjacency.T)
        adjacency.fill_diagonal_(1.0)
        self.modal_adjacency.copy_(adjacency.clamp(min=0.0))
        self._refresh_adjacency_channels()

    def set_response_features(self, response_features) -> None:
        """Attach fixed response descriptors to graph tokens.

        Expected shape is ``(n_nodes + n_edges, response_feature_dim)``. Use
        zeros for unobserved tokens.
        """
        features = torch.as_tensor(
            response_features,
            dtype=self.mass0.dtype,
            device=self.mass0.device,
        )
        expected = (self.n_tokens, self.config.response_feature_dim)
        if tuple(features.shape) != expected:
            raise ValueError(f"response_features must have shape {expected}, got {tuple(features.shape)}")
        self.response_features.copy_(features)

    def _base_features(self) -> torch.Tensor:
        floor_coord = torch.linspace(0.0, 1.0, self.n_dof, dtype=self.mass0.dtype, device=self.mass0.device)
        node_type = torch.zeros(self.n_nodes, dtype=self.mass0.dtype, device=self.mass0.device)
        edge_type = torch.ones(self.n_edges, dtype=self.mass0.dtype, device=self.mass0.device)

        node_features = torch.stack(
            [
                node_type,
                floor_coord,
                _standardize(torch.log(self.mass0.clamp(min=1e-12))),
                torch.zeros_like(floor_coord),
                torch.zeros_like(floor_coord),
                torch.ones_like(floor_coord),
                torch.zeros_like(floor_coord),
            ],
            dim=1,
        )
        edge_features = torch.stack(
            [
                edge_type,
                floor_coord,
                torch.zeros_like(floor_coord),
                _standardize(torch.log(self.edge_k0.clamp(min=1e-12))),
                _standardize(torch.log(self.edge_c0.clamp(min=1e-12))),
                torch.zeros_like(floor_coord),
                torch.ones_like(floor_coord),
            ],
            dim=1,
        )
        return torch.cat([node_features, edge_features], dim=0)

    def _encode(self) -> torch.Tensor:
        features = self._base_features()
        if self.config.response_feature_dim:
            features = torch.cat([features, self.response_features], dim=1)
        type_index = features[:, 0].long()
        x = self.input_encoder(features) + self.token_type_embedding(type_index)
        attention_bias = self.distance_bias(self.distance_index).permute(2, 0, 1)
        for layer in self.layers:
            x = layer(x, self.adjacency_channels, attention_bias)
        return x

    def adjacency_channel_weights(self) -> torch.Tensor:
        return torch.stack([torch.softmax(layer.local_channel_logits, dim=0) for layer in self.layers], dim=0)

    @staticmethod
    def _bounded_log_scale(raw_values: torch.Tensor, bound: float, enabled: bool) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(raw_values.reshape(-1))
        return float(bound) * torch.tanh(raw_values.reshape(-1))

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        encoded = self._encode()
        node_h = encoded[: self.n_nodes]
        edge_h = encoded[self.n_nodes :]
        direct_scale = float(self.config.direct_parameter_scale)
        correction_scale = float(self.config.transformer_correction_scale)
        mass_log = self._bounded_log_scale(
            direct_scale * self.mass_token_raw + correction_scale * self.mass_head(node_h).reshape(-1),
            self.config.mass_log_bound,
            self.config.train_mass,
        )
        stiffness_log = self._bounded_log_scale(
            direct_scale * self.stiffness_token_raw + correction_scale * self.stiffness_head(edge_h).reshape(-1),
            self.config.stiffness_log_bound,
            self.config.train_stiffness,
        )
        damping_log = self._bounded_log_scale(
            direct_scale * self.damping_token_raw + correction_scale * self.damping_head(edge_h).reshape(-1),
            self.config.damping_log_bound,
            self.config.train_damping,
        )
        return {"mass": mass_log, "stiffness": stiffness_log, "damping": damping_log}

    def values(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logs = self.current_log_scales()
        mass = self.mass0 * torch.exp(logs["mass"])
        stiffness = self.edge_k0 * torch.exp(logs["stiffness"])
        damping = self.edge_c0 * torch.exp(logs["damping"])
        return mass, stiffness, damping

    def assemble_edge_matrix(self, edge_values: torch.Tensor) -> torch.Tensor:
        edge_values = edge_values.reshape(-1, 1)
        return self.incidence.T @ (edge_values * self.incidence)

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass, stiffness, damping = self.values()
        mass_matrix = torch.diag(mass)
        stiffness_matrix = self.assemble_edge_matrix(stiffness)
        damping_matrix = self.assemble_edge_matrix(damping)
        return mass_matrix, damping_matrix, stiffness_matrix

    def prior_loss(
        self,
        sigmas: dict[str, float] | None = None,
        smooth_weight: float = 0.25,
        sparsity_weight: float = 0.0,
        value_smooth_weight: float = 0.0,
    ) -> torch.Tensor:
        sigmas = sigmas or {"mass": 0.20, "stiffness": 0.45, "damping": 0.70}
        logs = self.current_log_scales()
        center_terms = []
        smooth_terms = []
        for name, log_values in logs.items():
            sigma = float(sigmas[name])
            center_terms.append(torch.mean((log_values / sigma) ** 2))
            if log_values.numel() > 1:
                smooth_terms.append(torch.mean((log_values[1:] - log_values[:-1]) ** 2) / (sigma**2))
        center_loss = torch.mean(torch.stack(center_terms))
        smooth_loss = torch.mean(torch.stack(smooth_terms)) if smooth_terms else torch.zeros_like(center_loss)
        stiffness_damage = 1.0 - torch.exp(logs["stiffness"])
        sparsity_loss = torch.mean(torch.abs(stiffness_damage))
        _, stiffness, _ = self.values()
        log_stiffness = torch.log(stiffness.clamp(min=1e-12))
        value_smooth_loss = torch.mean((log_stiffness[1:] - log_stiffness[:-1]) ** 2)
        return (
            center_loss
            + float(smooth_weight) * smooth_loss
            + float(sparsity_weight) * sparsity_loss
            + float(value_smooth_weight) * value_smooth_loss
        )

    def parameter_ratios(self) -> dict[str, torch.Tensor]:
        mass, stiffness, damping = self.values()
        return {
            "mass": mass / self.mass0,
            "stiffness": stiffness / self.edge_k0,
            "damping": damping / self.edge_c0,
        }


class TypedNodeEdgeGraphTransformer(nn.Module):
    """Physics-typed node-edge graph identifier for M/K/C.

    The hidden states are separated by parameter type: mass states live on
    floor nodes, while stiffness and damping states live on inter-story
    restoring-force components. Node-edge propagation is explicitly guided by
    the absolute shear incidence matrix ``|B|`` and its transpose.
    """

    def __init__(
        self,
        mass_node_initial,
        edge_stiffness_initial,
        edge_damping_initial,
        config: GraphTransformerConfig | None = None,
    ):
        super().__init__()
        self.config = config or GraphTransformerConfig()
        dtype = torch.get_default_dtype()

        mass0 = _as_1d_tensor(mass_node_initial, dtype=dtype)
        edge_k0 = _as_1d_tensor(edge_stiffness_initial, dtype=dtype)
        edge_c0 = _as_1d_tensor(edge_damping_initial, dtype=dtype)
        if not (mass0.numel() == edge_k0.numel() == edge_c0.numel()):
            raise ValueError("TypedNodeEdgeGraphTransformer expects equal M/K/C parameter counts")

        self.n_dof = int(mass0.numel())
        self.n_nodes = self.n_dof
        self.n_edges = self.n_dof
        self.n_tokens = self.n_nodes + self.n_edges

        self.register_buffer("mass0", mass0)
        self.register_buffer("edge_k0", edge_k0)
        self.register_buffer("edge_c0", edge_c0)
        incidence = build_shear_incidence(self.n_dof, dtype=dtype)
        self.register_buffer("incidence", incidence)
        incidence_abs = torch.abs(incidence)
        self.register_buffer("edge_from_node", _row_normalize(incidence_abs))
        self.register_buffer("node_from_edge", _row_normalize(incidence_abs.T))

        node_topology = self._build_node_topology(dtype=dtype)
        edge_topology = self._build_edge_topology(dtype=dtype)
        self.register_buffer("node_topology_adjacency", node_topology)
        self.register_buffer("edge_topology_adjacency", edge_topology)
        self.register_buffer("node_physics_adjacency", self._build_node_physics_adjacency(dtype=dtype))
        self.register_buffer("edge_physics_adjacency", self._build_edge_physics_adjacency(dtype=dtype))
        self.register_buffer("node_modal_adjacency", torch.eye(self.n_nodes, dtype=dtype))
        self.register_buffer("edge_modal_adjacency", torch.eye(self.n_edges, dtype=dtype))

        channel_names = ["topology"]
        channel_weights = [float(self.config.topology_adjacency_weight)]
        if self.config.use_physics_adjacency:
            channel_names.append("mass_normalized_stiffness")
            channel_weights.append(float(self.config.physics_adjacency_weight))
        if self.config.use_modal_adjacency:
            channel_names.append("modal_participation")
            channel_weights.append(float(self.config.modal_adjacency_weight))
        self.adjacency_channel_names = channel_names
        self.register_buffer("node_adjacency_channels", torch.zeros(len(channel_names), self.n_nodes, self.n_nodes, dtype=dtype))
        self.register_buffer("edge_adjacency_channels", torch.zeros(len(channel_names), self.n_edges, self.n_edges, dtype=dtype))
        self._refresh_adjacency_channels()

        node_feature_dim = 3 + self.config.response_feature_dim
        edge_feature_dim = 3 + self.config.response_feature_dim
        self.mass_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.stiffness_encoder = nn.Sequential(
            nn.Linear(edge_feature_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.damping_encoder = nn.Sequential(
            nn.Linear(edge_feature_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                _TypedNodeEdgeBlock(
                    self.config.hidden_dim,
                    self.config.dropout,
                    num_node_channels=len(channel_names),
                    num_edge_channels=len(channel_names),
                    node_channel_weights=channel_weights,
                    edge_channel_weights=channel_weights,
                )
                for _ in range(self.config.num_layers)
            ]
        )

        self.mass_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.stiffness_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))
        self.damping_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))
        self.mass_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.stiffness_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.damping_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.register_buffer(
            "response_features",
            torch.zeros(self.n_tokens, self.config.response_feature_dim, dtype=dtype),
        )
        for head in (self.mass_head, self.stiffness_head, self.damping_head):
            nn.init.zeros_(head.weight)

    def _build_node_topology(self, dtype=None) -> torch.Tensor:
        adjacency = torch.eye(self.n_nodes, dtype=dtype)
        for i in range(self.n_nodes - 1):
            adjacency[i, i + 1] = 1.0
            adjacency[i + 1, i] = 1.0
        return adjacency

    def _build_edge_topology(self, dtype=None) -> torch.Tensor:
        adjacency = torch.eye(self.n_edges, dtype=dtype)
        for i in range(self.n_edges - 1):
            adjacency[i, i + 1] = 1.0
            adjacency[i + 1, i] = 1.0
        return adjacency

    def _build_node_physics_adjacency(self, dtype=None) -> torch.Tensor:
        mass = self.mass0.to(dtype=dtype).clamp(min=1e-8)
        stiffness = self.edge_k0.to(dtype=dtype).clamp(min=1e-8)
        stiffness_matrix = self.incidence.T @ (stiffness.reshape(-1, 1) * self.incidence)
        mass_norm = torch.sqrt(torch.outer(mass, mass)).clamp(min=1e-8)
        adjacency = torch.abs(stiffness_matrix) / mass_norm
        adjacency = adjacency / adjacency.max().clamp(min=1e-8)
        adjacency.fill_diagonal_(1.0)
        return adjacency.clamp(min=0.0)

    def _build_edge_physics_adjacency(self, dtype=None) -> torch.Tensor:
        mass = self.mass0.to(dtype=dtype).clamp(min=1e-8)
        stiffness = self.edge_k0.to(dtype=dtype).clamp(min=1e-8)
        damping = self.edge_c0.to(dtype=dtype).clamp(min=1e-8)
        flexibility_coupling = self.incidence @ torch.diag(1.0 / mass) @ self.incidence.T
        strength = 0.85 * stiffness / stiffness.mean().clamp(min=1e-8)
        strength = strength + 0.15 * damping / damping.mean().clamp(min=1e-8)
        strength = strength / strength.max().clamp(min=1e-8)
        adjacency = torch.abs(flexibility_coupling)
        adjacency = adjacency / adjacency.max().clamp(min=1e-8)
        adjacency = adjacency * torch.sqrt(torch.outer(strength, strength)).clamp(min=1e-8)
        adjacency.fill_diagonal_(1.0)
        return adjacency.clamp(min=0.0)

    def _refresh_adjacency_channels(self) -> None:
        node_channels = [_row_normalize(self.node_topology_adjacency)]
        edge_channels = [_row_normalize(self.edge_topology_adjacency)]
        if self.config.use_physics_adjacency:
            node_channels.append(_row_normalize(self.node_physics_adjacency))
            edge_channels.append(_row_normalize(self.edge_physics_adjacency))
        if self.config.use_modal_adjacency:
            node_channels.append(_row_normalize(self.node_modal_adjacency))
            edge_channels.append(_row_normalize(self.edge_modal_adjacency))
        self.node_adjacency_channels.copy_(torch.stack(node_channels, dim=0))
        self.edge_adjacency_channels.copy_(torch.stack(edge_channels, dim=0))

    def set_modal_coupling(self, mode_shapes, modal_omega=None) -> None:
        phi = torch.as_tensor(mode_shapes, dtype=self.mass0.dtype, device=self.mass0.device)
        if phi.ndim != 2 or phi.shape[0] != self.n_dof:
            raise ValueError(f"mode_shapes must have shape ({self.n_dof}, n_modes)")
        if modal_omega is None:
            weights = torch.ones(phi.shape[1], dtype=phi.dtype, device=phi.device)
        else:
            omega = torch.as_tensor(modal_omega, dtype=phi.dtype, device=phi.device).reshape(-1)
            weights = 1.0 / omega[: phi.shape[1]].clamp(min=1e-8) ** 2
        weights = weights / weights.sum().clamp(min=1e-8)
        phi = phi / torch.max(torch.abs(phi), dim=0, keepdim=True).values.clamp(min=1e-8)
        drift = self.incidence @ phi
        node_modal = (torch.abs(phi) * weights.reshape(1, -1)) @ torch.abs(phi).T
        edge_modal = (torch.abs(drift) * weights.reshape(1, -1)) @ torch.abs(drift).T
        node_modal = node_modal / node_modal.max().clamp(min=1e-8)
        edge_modal = edge_modal / edge_modal.max().clamp(min=1e-8)
        node_modal = 0.5 * (node_modal + node_modal.T)
        edge_modal = 0.5 * (edge_modal + edge_modal.T)
        node_modal.fill_diagonal_(1.0)
        edge_modal.fill_diagonal_(1.0)
        self.node_modal_adjacency.copy_(node_modal.clamp(min=0.0))
        self.edge_modal_adjacency.copy_(edge_modal.clamp(min=0.0))
        self._refresh_adjacency_channels()

    def set_response_features(self, response_features) -> None:
        features = torch.as_tensor(
            response_features,
            dtype=self.mass0.dtype,
            device=self.mass0.device,
        )
        expected = (self.n_tokens, self.config.response_feature_dim)
        if tuple(features.shape) != expected:
            raise ValueError(f"response_features must have shape {expected}, got {tuple(features.shape)}")
        self.response_features.copy_(features)

    def _initial_hidden_states(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        floor_coord = torch.linspace(0.0, 1.0, self.n_dof, dtype=self.mass0.dtype, device=self.mass0.device)
        node_response = self.response_features[: self.n_nodes]
        edge_response = self.response_features[self.n_nodes :]
        mass_features = torch.cat(
            [
                floor_coord.reshape(-1, 1),
                _standardize(torch.log(self.mass0.clamp(min=1e-12))).reshape(-1, 1),
                torch.ones_like(floor_coord).reshape(-1, 1),
                node_response,
            ],
            dim=1,
        )
        stiffness_features = torch.cat(
            [
                floor_coord.reshape(-1, 1),
                _standardize(torch.log(self.edge_k0.clamp(min=1e-12))).reshape(-1, 1),
                torch.ones_like(floor_coord).reshape(-1, 1),
                edge_response,
            ],
            dim=1,
        )
        damping_features = torch.cat(
            [
                floor_coord.reshape(-1, 1),
                _standardize(torch.log(self.edge_c0.clamp(min=1e-12))).reshape(-1, 1),
                torch.ones_like(floor_coord).reshape(-1, 1),
                edge_response,
            ],
            dim=1,
        )
        return (
            self.mass_encoder(mass_features),
            self.stiffness_encoder(stiffness_features),
            self.damping_encoder(damping_features),
        )

    def _encode(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_m, h_k, h_c = self._initial_hidden_states()
        for layer in self.layers:
            h_m, h_k, h_c = layer(
                h_m,
                h_k,
                h_c,
                self.node_adjacency_channels,
                self.edge_adjacency_channels,
                self.edge_from_node,
                self.node_from_edge,
            )
        return h_m, h_k, h_c

    def adjacency_channel_weights(self) -> torch.Tensor:
        return torch.stack(
            [
                torch.stack(
                    [
                        torch.softmax(layer.node_channel_logits, dim=0),
                        torch.softmax(layer.edge_channel_logits, dim=0),
                    ],
                    dim=0,
                )
                for layer in self.layers
            ],
            dim=0,
        )

    @staticmethod
    def _bounded_log_scale(raw_values: torch.Tensor, bound: float, enabled: bool) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(raw_values.reshape(-1))
        return float(bound) * torch.tanh(raw_values.reshape(-1))

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        h_m, h_k, h_c = self._encode()
        direct_scale = float(self.config.direct_parameter_scale)
        correction_scale = float(self.config.transformer_correction_scale)
        return {
            "mass": self._bounded_log_scale(
                direct_scale * self.mass_token_raw + correction_scale * self.mass_head(h_m).reshape(-1),
                self.config.mass_log_bound,
                self.config.train_mass,
            ),
            "stiffness": self._bounded_log_scale(
                direct_scale * self.stiffness_token_raw + correction_scale * self.stiffness_head(h_k).reshape(-1),
                self.config.stiffness_log_bound,
                self.config.train_stiffness,
            ),
            "damping": self._bounded_log_scale(
                direct_scale * self.damping_token_raw + correction_scale * self.damping_head(h_c).reshape(-1),
                self.config.damping_log_bound,
                self.config.train_damping,
            ),
        }

    def values(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logs = self.current_log_scales()
        mass = self.mass0 * torch.exp(logs["mass"])
        stiffness = self.edge_k0 * torch.exp(logs["stiffness"])
        damping = self.edge_c0 * torch.exp(logs["damping"])
        return mass, stiffness, damping

    def assemble_edge_matrix(self, edge_values: torch.Tensor) -> torch.Tensor:
        edge_values = edge_values.reshape(-1, 1)
        return self.incidence.T @ (edge_values * self.incidence)

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass, stiffness, damping = self.values()
        mass_matrix = torch.diag(mass)
        stiffness_matrix = self.assemble_edge_matrix(stiffness)
        damping_matrix = self.assemble_edge_matrix(damping)
        return mass_matrix, damping_matrix, stiffness_matrix

    def prior_loss(
        self,
        sigmas: dict[str, float] | None = None,
        smooth_weight: float = 0.25,
        sparsity_weight: float = 0.0,
        value_smooth_weight: float = 0.0,
    ) -> torch.Tensor:
        sigmas = sigmas or {"mass": 0.20, "stiffness": 0.45, "damping": 0.70}
        logs = self.current_log_scales()
        center_terms = []
        smooth_terms = []
        for name, log_values in logs.items():
            sigma = float(sigmas[name])
            center_terms.append(torch.mean((log_values / sigma) ** 2))
            if log_values.numel() > 1:
                smooth_terms.append(torch.mean((log_values[1:] - log_values[:-1]) ** 2) / (sigma**2))
        center_loss = torch.mean(torch.stack(center_terms))
        smooth_loss = torch.mean(torch.stack(smooth_terms)) if smooth_terms else torch.zeros_like(center_loss)
        stiffness_damage = 1.0 - torch.exp(logs["stiffness"])
        sparsity_loss = torch.mean(torch.abs(stiffness_damage))
        _, stiffness, _ = self.values()
        log_stiffness = torch.log(stiffness.clamp(min=1e-12))
        value_smooth_loss = torch.mean((log_stiffness[1:] - log_stiffness[:-1]) ** 2)
        return (
            center_loss
            + float(smooth_weight) * smooth_loss
            + float(sparsity_weight) * sparsity_loss
            + float(value_smooth_weight) * value_smooth_loss
        )

    def parameter_ratios(self) -> dict[str, torch.Tensor]:
        mass, stiffness, damping = self.values()
        return {
            "mass": mass / self.mass0,
            "stiffness": stiffness / self.edge_k0,
            "damping": damping / self.edge_c0,
        }


class DirectParameterIdentifier(nn.Module):
    """Direct positive M/C/K parameter vector without neural message passing."""

    def __init__(
        self,
        mass_node_initial,
        edge_stiffness_initial,
        edge_damping_initial,
        config: GraphTransformerConfig | None = None,
    ):
        super().__init__()
        self.config = config or GraphTransformerConfig()
        dtype = torch.get_default_dtype()
        mass0 = _as_1d_tensor(mass_node_initial, dtype=dtype)
        edge_k0 = _as_1d_tensor(edge_stiffness_initial, dtype=dtype)
        edge_c0 = _as_1d_tensor(edge_damping_initial, dtype=dtype)
        if not (mass0.numel() == edge_k0.numel() == edge_c0.numel()):
            raise ValueError("DirectParameterIdentifier expects equal M/K/C parameter counts")
        self.n_dof = int(mass0.numel())
        self.n_nodes = self.n_dof
        self.n_edges = self.n_dof
        self.n_tokens = self.n_nodes + self.n_edges
        self.register_buffer("mass0", mass0)
        self.register_buffer("edge_k0", edge_k0)
        self.register_buffer("edge_c0", edge_c0)
        self.register_buffer("incidence", build_shear_incidence(self.n_dof, dtype=dtype))
        self.mass_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.stiffness_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))
        self.damping_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))

    def set_response_features(self, _response_features) -> None:
        return None

    def set_modal_coupling(self, _mode_shapes, _modal_omega=None) -> None:
        return None

    @staticmethod
    def _bounded_log_scale(raw_values: torch.Tensor, bound: float, enabled: bool) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(raw_values.reshape(-1))
        return float(bound) * torch.tanh(raw_values.reshape(-1))

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        direct_scale = float(self.config.direct_parameter_scale)
        return {
            "mass": self._bounded_log_scale(
                direct_scale * self.mass_token_raw,
                self.config.mass_log_bound,
                self.config.train_mass,
            ),
            "stiffness": self._bounded_log_scale(
                direct_scale * self.stiffness_token_raw,
                self.config.stiffness_log_bound,
                self.config.train_stiffness,
            ),
            "damping": self._bounded_log_scale(
                direct_scale * self.damping_token_raw,
                self.config.damping_log_bound,
                self.config.train_damping,
            ),
        }

    def values(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logs = self.current_log_scales()
        mass = self.mass0 * torch.exp(logs["mass"])
        stiffness = self.edge_k0 * torch.exp(logs["stiffness"])
        damping = self.edge_c0 * torch.exp(logs["damping"])
        return mass, stiffness, damping

    def assemble_edge_matrix(self, edge_values: torch.Tensor) -> torch.Tensor:
        edge_values = edge_values.reshape(-1, 1)
        return self.incidence.T @ (edge_values * self.incidence)

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass, stiffness, damping = self.values()
        mass_matrix = torch.diag(mass)
        stiffness_matrix = self.assemble_edge_matrix(stiffness)
        damping_matrix = self.assemble_edge_matrix(damping)
        return mass_matrix, damping_matrix, stiffness_matrix

    def prior_loss(
        self,
        sigmas: dict[str, float] | None = None,
        smooth_weight: float = 0.25,
        sparsity_weight: float = 0.0,
        value_smooth_weight: float = 0.0,
    ) -> torch.Tensor:
        sigmas = sigmas or {"mass": 0.20, "stiffness": 0.45, "damping": 0.70}
        logs = self.current_log_scales()
        center_terms = []
        smooth_terms = []
        for name, log_values in logs.items():
            sigma = float(sigmas[name])
            center_terms.append(torch.mean((log_values / sigma) ** 2))
            if log_values.numel() > 1:
                smooth_terms.append(torch.mean((log_values[1:] - log_values[:-1]) ** 2) / (sigma**2))
        center_loss = torch.mean(torch.stack(center_terms))
        smooth_loss = torch.mean(torch.stack(smooth_terms)) if smooth_terms else torch.zeros_like(center_loss)
        stiffness_damage = 1.0 - torch.exp(logs["stiffness"])
        sparsity_loss = torch.mean(torch.abs(stiffness_damage))
        _, stiffness, _ = self.values()
        log_stiffness = torch.log(stiffness.clamp(min=1e-12))
        value_smooth_loss = torch.mean((log_stiffness[1:] - log_stiffness[:-1]) ** 2)
        return (
            center_loss
            + float(smooth_weight) * smooth_loss
            + float(sparsity_weight) * sparsity_loss
            + float(value_smooth_weight) * value_smooth_loss
        )

    def parameter_ratios(self) -> dict[str, torch.Tensor]:
        mass, stiffness, damping = self.values()
        return {
            "mass": mass / self.mass0,
            "stiffness": stiffness / self.edge_k0,
            "damping": damping / self.edge_c0,
        }


class LocalMLPParameterIdentifier(nn.Module):
    """No-graph local MLP baseline for positive M/C/K parameters."""

    def __init__(
        self,
        mass_node_initial,
        edge_stiffness_initial,
        edge_damping_initial,
        config: GraphTransformerConfig | None = None,
    ):
        super().__init__()
        self.config = config or GraphTransformerConfig()
        dtype = torch.get_default_dtype()
        mass0 = _as_1d_tensor(mass_node_initial, dtype=dtype)
        edge_k0 = _as_1d_tensor(edge_stiffness_initial, dtype=dtype)
        edge_c0 = _as_1d_tensor(edge_damping_initial, dtype=dtype)
        if not (mass0.numel() == edge_k0.numel() == edge_c0.numel()):
            raise ValueError("LocalMLPParameterIdentifier expects equal M/K/C parameter counts")
        self.n_dof = int(mass0.numel())
        self.n_nodes = self.n_dof
        self.n_edges = self.n_dof
        self.n_tokens = self.n_nodes + self.n_edges
        self.register_buffer("mass0", mass0)
        self.register_buffer("edge_k0", edge_k0)
        self.register_buffer("edge_c0", edge_c0)
        self.register_buffer("incidence", build_shear_incidence(self.n_dof, dtype=dtype))
        self.mass_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.stiffness_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))
        self.damping_token_raw = nn.Parameter(torch.zeros(self.n_edges, dtype=dtype))

        base_dim = 7 + self.config.response_feature_dim
        self.input_encoder = nn.Sequential(
            nn.Linear(base_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.GELU(),
        )
        self.mass_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.stiffness_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.damping_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.register_buffer(
            "response_features",
            torch.zeros(self.n_tokens, self.config.response_feature_dim, dtype=dtype),
        )
        for head in (self.mass_head, self.stiffness_head, self.damping_head):
            nn.init.zeros_(head.weight)

    def set_response_features(self, response_features) -> None:
        features = torch.as_tensor(
            response_features,
            dtype=self.mass0.dtype,
            device=self.mass0.device,
        )
        expected = (self.n_tokens, self.config.response_feature_dim)
        if tuple(features.shape) != expected:
            raise ValueError(f"response_features must have shape {expected}, got {tuple(features.shape)}")
        self.response_features.copy_(features)

    def set_modal_coupling(self, _mode_shapes, _modal_omega=None) -> None:
        return None

    def _base_features(self) -> torch.Tensor:
        floor_coord = torch.linspace(0.0, 1.0, self.n_dof, dtype=self.mass0.dtype, device=self.mass0.device)
        node_type = torch.zeros(self.n_nodes, dtype=self.mass0.dtype, device=self.mass0.device)
        edge_type = torch.ones(self.n_edges, dtype=self.mass0.dtype, device=self.mass0.device)
        node_features = torch.stack(
            [
                node_type,
                floor_coord,
                _standardize(torch.log(self.mass0.clamp(min=1e-12))),
                torch.zeros_like(floor_coord),
                torch.zeros_like(floor_coord),
                torch.ones_like(floor_coord),
                torch.zeros_like(floor_coord),
            ],
            dim=1,
        )
        edge_features = torch.stack(
            [
                edge_type,
                floor_coord,
                torch.zeros_like(floor_coord),
                _standardize(torch.log(self.edge_k0.clamp(min=1e-12))),
                _standardize(torch.log(self.edge_c0.clamp(min=1e-12))),
                torch.zeros_like(floor_coord),
                torch.ones_like(floor_coord),
            ],
            dim=1,
        )
        return torch.cat([node_features, edge_features], dim=0)

    def _encode(self) -> torch.Tensor:
        features = self._base_features()
        if self.config.response_feature_dim:
            features = torch.cat([features, self.response_features], dim=1)
        return self.input_encoder(features)

    @staticmethod
    def _bounded_log_scale(raw_values: torch.Tensor, bound: float, enabled: bool) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(raw_values.reshape(-1))
        return float(bound) * torch.tanh(raw_values.reshape(-1))

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        encoded = self._encode()
        node_h = encoded[: self.n_nodes]
        edge_h = encoded[self.n_nodes :]
        direct_scale = float(self.config.direct_parameter_scale)
        correction_scale = float(self.config.transformer_correction_scale)
        return {
            "mass": self._bounded_log_scale(
                direct_scale * self.mass_token_raw + correction_scale * self.mass_head(node_h).reshape(-1),
                self.config.mass_log_bound,
                self.config.train_mass,
            ),
            "stiffness": self._bounded_log_scale(
                direct_scale * self.stiffness_token_raw + correction_scale * self.stiffness_head(edge_h).reshape(-1),
                self.config.stiffness_log_bound,
                self.config.train_stiffness,
            ),
            "damping": self._bounded_log_scale(
                direct_scale * self.damping_token_raw + correction_scale * self.damping_head(edge_h).reshape(-1),
                self.config.damping_log_bound,
                self.config.train_damping,
            ),
        }

    def values(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logs = self.current_log_scales()
        mass = self.mass0 * torch.exp(logs["mass"])
        stiffness = self.edge_k0 * torch.exp(logs["stiffness"])
        damping = self.edge_c0 * torch.exp(logs["damping"])
        return mass, stiffness, damping

    def assemble_edge_matrix(self, edge_values: torch.Tensor) -> torch.Tensor:
        edge_values = edge_values.reshape(-1, 1)
        return self.incidence.T @ (edge_values * self.incidence)

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass, stiffness, damping = self.values()
        mass_matrix = torch.diag(mass)
        stiffness_matrix = self.assemble_edge_matrix(stiffness)
        damping_matrix = self.assemble_edge_matrix(damping)
        return mass_matrix, damping_matrix, stiffness_matrix

    def prior_loss(
        self,
        sigmas: dict[str, float] | None = None,
        smooth_weight: float = 0.25,
        sparsity_weight: float = 0.0,
        value_smooth_weight: float = 0.0,
    ) -> torch.Tensor:
        sigmas = sigmas or {"mass": 0.20, "stiffness": 0.45, "damping": 0.70}
        logs = self.current_log_scales()
        center_terms = []
        smooth_terms = []
        for name, log_values in logs.items():
            sigma = float(sigmas[name])
            center_terms.append(torch.mean((log_values / sigma) ** 2))
            if log_values.numel() > 1:
                smooth_terms.append(torch.mean((log_values[1:] - log_values[:-1]) ** 2) / (sigma**2))
        center_loss = torch.mean(torch.stack(center_terms))
        smooth_loss = torch.mean(torch.stack(smooth_terms)) if smooth_terms else torch.zeros_like(center_loss)
        stiffness_damage = 1.0 - torch.exp(logs["stiffness"])
        sparsity_loss = torch.mean(torch.abs(stiffness_damage))
        _, stiffness, _ = self.values()
        log_stiffness = torch.log(stiffness.clamp(min=1e-12))
        value_smooth_loss = torch.mean((log_stiffness[1:] - log_stiffness[:-1]) ** 2)
        return (
            center_loss
            + float(smooth_weight) * smooth_loss
            + float(sparsity_weight) * sparsity_loss
            + float(value_smooth_weight) * value_smooth_loss
        )

    def parameter_ratios(self) -> dict[str, torch.Tensor]:
        mass, stiffness, damping = self.values()
        return {
            "mass": mass / self.mass0,
            "stiffness": stiffness / self.edge_k0,
            "damping": damping / self.edge_c0,
        }


class NodeParameterGraphTransformer(nn.Module):
    """Node-only graph transformer for story-cell M/C/K identification.

    Each floor node stores a local story cell parameter triplet
    ``(m_i, k_i, c_i)``. The story stiffness and damping are still assembled
    with the shear incidence matrix, but they are decoded from node embeddings
    instead of separate edge tokens.
    """

    def __init__(
        self,
        mass_node_initial,
        edge_stiffness_initial,
        edge_damping_initial,
        config: GraphTransformerConfig | None = None,
    ):
        super().__init__()
        self.config = config or GraphTransformerConfig()
        dtype = torch.get_default_dtype()

        mass0 = _as_1d_tensor(mass_node_initial, dtype=dtype)
        edge_k0 = _as_1d_tensor(edge_stiffness_initial, dtype=dtype)
        edge_c0 = _as_1d_tensor(edge_damping_initial, dtype=dtype)
        if not (mass0.numel() == edge_k0.numel() == edge_c0.numel()):
            raise ValueError("NodeParameterGraphTransformer expects equal M/K/C parameter counts")

        self.n_dof = int(mass0.numel())
        self.n_nodes = self.n_dof
        self.n_edges = self.n_dof
        self.n_tokens = self.n_nodes

        self.register_buffer("mass0", mass0)
        self.register_buffer("edge_k0", edge_k0)
        self.register_buffer("edge_c0", edge_c0)
        self.register_buffer("incidence", build_shear_incidence(self.n_dof, dtype=dtype))

        adjacency = self._build_node_adjacency(dtype=dtype)
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("topology_adjacency", adjacency)
        self.register_buffer("physics_adjacency", self._build_physics_adjacency(dtype=dtype))
        self.register_buffer("modal_adjacency", torch.eye(self.n_tokens, dtype=dtype))
        channel_names = ["topology"]
        channel_weights = [float(self.config.topology_adjacency_weight)]
        if self.config.use_physics_adjacency:
            channel_names.append("mass_normalized_stiffness")
            channel_weights.append(float(self.config.physics_adjacency_weight))
        if self.config.use_modal_adjacency:
            channel_names.append("modal_participation")
            channel_weights.append(float(self.config.modal_adjacency_weight))
        self.adjacency_channel_names = channel_names
        self.register_buffer("adjacency_channels", torch.zeros(len(channel_names), self.n_tokens, self.n_tokens, dtype=dtype))
        self._refresh_adjacency_channels()
        distance = _pairwise_shortest_paths(adjacency, self.config.max_distance)
        self.register_buffer("distance_index", distance)

        base_dim = 5 + self.config.response_feature_dim
        self.input_encoder = nn.Sequential(
            nn.Linear(base_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.distance_bias = nn.Embedding(self.config.max_distance + 1, self.config.num_heads)
        self.layers = nn.ModuleList(
            [
                _GraphGPSBlock(
                    self.config.hidden_dim,
                    self.config.num_heads,
                    self.config.dropout,
                    num_adjacency_channels=len(channel_names),
                    adjacency_channel_weights=channel_weights,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        self.mass_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.stiffness_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.damping_token_raw = nn.Parameter(torch.zeros(self.n_nodes, dtype=dtype))
        self.mass_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.stiffness_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.damping_head = nn.Linear(self.config.hidden_dim, 1, bias=False)
        self.register_buffer(
            "response_features",
            torch.zeros(self.n_tokens, self.config.response_feature_dim, dtype=dtype),
        )
        self._reset_output_heads()

    def _reset_output_heads(self) -> None:
        for head in (self.mass_head, self.stiffness_head, self.damping_head):
            nn.init.zeros_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def _build_node_adjacency(self, dtype=None) -> torch.Tensor:
        adjacency = torch.eye(self.n_tokens, dtype=dtype)
        for i in range(self.n_tokens - 1):
            adjacency[i, i + 1] = 1.0
            adjacency[i + 1, i] = 1.0
        return adjacency

    def _build_physics_adjacency(self, dtype=None) -> torch.Tensor:
        mass = self.mass0.to(dtype=dtype).clamp(min=1e-8)
        stiffness = self.edge_k0.to(dtype=dtype).clamp(min=1e-8)
        stiffness_matrix = self.incidence.T @ (stiffness.reshape(-1, 1) * self.incidence)
        mass_norm = torch.sqrt(torch.outer(mass, mass)).clamp(min=1e-8)
        adjacency = torch.abs(stiffness_matrix) / mass_norm
        adjacency = adjacency / adjacency.max().clamp(min=1e-8)
        adjacency.fill_diagonal_(1.0)
        return adjacency.clamp(min=0.0)

    def _refresh_adjacency_channels(self) -> None:
        channels = [_row_normalize(self.topology_adjacency)]
        if self.config.use_physics_adjacency:
            channels.append(_row_normalize(self.physics_adjacency))
        if self.config.use_modal_adjacency:
            channels.append(_row_normalize(self.modal_adjacency))
        self.adjacency_channels.copy_(torch.stack(channels, dim=0))

    def set_modal_coupling(self, mode_shapes, modal_omega=None) -> None:
        phi = torch.as_tensor(mode_shapes, dtype=self.mass0.dtype, device=self.mass0.device)
        if phi.ndim != 2 or phi.shape[0] != self.n_dof:
            raise ValueError(f"mode_shapes must have shape ({self.n_dof}, n_modes)")
        if modal_omega is None:
            weights = torch.ones(phi.shape[1], dtype=phi.dtype, device=phi.device)
        else:
            omega = torch.as_tensor(modal_omega, dtype=phi.dtype, device=phi.device).reshape(-1)
            weights = 1.0 / omega[: phi.shape[1]].clamp(min=1e-8) ** 2
        weights = weights / weights.sum().clamp(min=1e-8)
        phi = phi / torch.max(torch.abs(phi), dim=0, keepdim=True).values.clamp(min=1e-8)
        adjacency = (torch.abs(phi) * weights.reshape(1, -1)) @ torch.abs(phi).T
        adjacency = adjacency / adjacency.max().clamp(min=1e-8)
        adjacency = 0.5 * (adjacency + adjacency.T)
        adjacency.fill_diagonal_(1.0)
        self.modal_adjacency.copy_(adjacency.clamp(min=0.0))
        self._refresh_adjacency_channels()

    def set_response_features(self, response_features) -> None:
        features = torch.as_tensor(
            response_features,
            dtype=self.mass0.dtype,
            device=self.mass0.device,
        )
        if tuple(features.shape) == (2 * self.n_tokens, self.config.response_feature_dim):
            features = features[: self.n_tokens]
        expected = (self.n_tokens, self.config.response_feature_dim)
        if tuple(features.shape) != expected:
            raise ValueError(f"response_features must have shape {expected}, got {tuple(features.shape)}")
        self.response_features.copy_(features)

    def _base_features(self) -> torch.Tensor:
        floor_coord = torch.linspace(0.0, 1.0, self.n_dof, dtype=self.mass0.dtype, device=self.mass0.device)
        features = torch.stack(
            [
                floor_coord,
                _standardize(torch.log(self.mass0.clamp(min=1e-12))),
                _standardize(torch.log(self.edge_k0.clamp(min=1e-12))),
                _standardize(torch.log(self.edge_c0.clamp(min=1e-12))),
                torch.ones_like(floor_coord),
            ],
            dim=1,
        )
        return features

    def _encode(self) -> torch.Tensor:
        features = self._base_features()
        if self.config.response_feature_dim:
            features = torch.cat([features, self.response_features], dim=1)
        x = self.input_encoder(features)
        attention_bias = self.distance_bias(self.distance_index).permute(2, 0, 1)
        for layer in self.layers:
            x = layer(x, self.adjacency_channels, attention_bias)
        return x

    def adjacency_channel_weights(self) -> torch.Tensor:
        return torch.stack([torch.softmax(layer.local_channel_logits, dim=0) for layer in self.layers], dim=0)

    @staticmethod
    def _bounded_log_scale(raw_values: torch.Tensor, bound: float, enabled: bool) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(raw_values.reshape(-1))
        return float(bound) * torch.tanh(raw_values.reshape(-1))

    def current_log_scales(self) -> dict[str, torch.Tensor]:
        encoded = self._encode()
        direct_scale = float(self.config.direct_parameter_scale)
        correction_scale = float(self.config.transformer_correction_scale)
        mass_log = self._bounded_log_scale(
            direct_scale * self.mass_token_raw + correction_scale * self.mass_head(encoded).reshape(-1),
            self.config.mass_log_bound,
            self.config.train_mass,
        )
        stiffness_log = self._bounded_log_scale(
            direct_scale * self.stiffness_token_raw + correction_scale * self.stiffness_head(encoded).reshape(-1),
            self.config.stiffness_log_bound,
            self.config.train_stiffness,
        )
        damping_log = self._bounded_log_scale(
            direct_scale * self.damping_token_raw + correction_scale * self.damping_head(encoded).reshape(-1),
            self.config.damping_log_bound,
            self.config.train_damping,
        )
        return {"mass": mass_log, "stiffness": stiffness_log, "damping": damping_log}

    def values(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logs = self.current_log_scales()
        mass = self.mass0 * torch.exp(logs["mass"])
        stiffness = self.edge_k0 * torch.exp(logs["stiffness"])
        damping = self.edge_c0 * torch.exp(logs["damping"])
        return mass, stiffness, damping

    def assemble_edge_matrix(self, edge_values: torch.Tensor) -> torch.Tensor:
        edge_values = edge_values.reshape(-1, 1)
        return self.incidence.T @ (edge_values * self.incidence)

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass, stiffness, damping = self.values()
        mass_matrix = torch.diag(mass)
        stiffness_matrix = self.assemble_edge_matrix(stiffness)
        damping_matrix = self.assemble_edge_matrix(damping)
        return mass_matrix, damping_matrix, stiffness_matrix

    def prior_loss(
        self,
        sigmas: dict[str, float] | None = None,
        smooth_weight: float = 0.25,
        sparsity_weight: float = 0.0,
        value_smooth_weight: float = 0.0,
    ) -> torch.Tensor:
        sigmas = sigmas or {"mass": 0.20, "stiffness": 0.45, "damping": 0.70}
        logs = self.current_log_scales()
        center_terms = []
        smooth_terms = []
        for name, log_values in logs.items():
            sigma = float(sigmas[name])
            center_terms.append(torch.mean((log_values / sigma) ** 2))
            if log_values.numel() > 1:
                smooth_terms.append(torch.mean((log_values[1:] - log_values[:-1]) ** 2) / (sigma**2))
        center_loss = torch.mean(torch.stack(center_terms))
        smooth_loss = torch.mean(torch.stack(smooth_terms)) if smooth_terms else torch.zeros_like(center_loss)
        stiffness_damage = 1.0 - torch.exp(logs["stiffness"])
        sparsity_loss = torch.mean(torch.abs(stiffness_damage))
        _, stiffness, _ = self.values()
        log_stiffness = torch.log(stiffness.clamp(min=1e-12))
        value_smooth_loss = torch.mean((log_stiffness[1:] - log_stiffness[:-1]) ** 2)
        return (
            center_loss
            + float(smooth_weight) * smooth_loss
            + float(sparsity_weight) * sparsity_loss
            + float(value_smooth_weight) * value_smooth_loss
        )

    def parameter_ratios(self) -> dict[str, torch.Tensor]:
        mass, stiffness, damping = self.values()
        return {
            "mass": mass / self.mass0,
            "stiffness": stiffness / self.edge_k0,
            "damping": damping / self.edge_c0,
        }
