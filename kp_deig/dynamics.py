"""Differentiable structural dynamics used by KF/EKF inversion.

The module keeps the existing linear shear-building convention:

    x = [u, v, ag]

and adds the Bouc-Wen augmented state:

    x = [u, v, z, ag]

All tensor operations are PyTorch operations so that windowed innovation
training and full-time L-BFGS refinement can backpropagate through the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


TensorDict = Mapping[str, torch.Tensor]


def incidence_matrix_torch(n: int, *, dtype: torch.dtype, device: torch.device | None = None) -> torch.Tensor:
    b_mat = torch.zeros((n, n), dtype=dtype, device=device)
    b_mat[0, 0] = 1.0
    if n > 1:
        idx = torch.arange(1, n, device=device)
        b_mat[idx, idx - 1] = -1.0
        b_mat[idx, idx] = 1.0
    return b_mat


def assemble_story_matrix(values: torch.Tensor, b_mat: torch.Tensor) -> torch.Tensor:
    values = values.reshape(-1)
    return b_mat.T @ (values.reshape(-1, 1) * b_mat)


def expand_story_value(value: torch.Tensor, n_story: int) -> torch.Tensor:
    value = torch.as_tensor(value)
    if value.numel() == 1:
        return value.reshape(()).expand(n_story)
    return value.reshape(n_story)


def symmetrize(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.T)


@dataclass
class StructuralDynamicsBase:
    """Common interface for structural state transition and observation."""

    dof: int
    sensor_idx: torch.Tensor
    integrator: str = "rk4"
    eps: float = 1.0e-8
    observation_type: str = "abs_acc"

    def state_dim(self) -> int:
        raise NotImplementedError

    def continuous_dynamics(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        raise NotImplementedError

    def discrete_transition(self, x: torch.Tensor, params: TensorDict, dt: float) -> torch.Tensor:
        if self.integrator == "rk4":
            return self._rk4_transition(x, params, dt)
        raise ValueError(f"Unsupported integrator: {self.integrator}")

    def observation_function(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        if str(self.observation_type) in {"disp", "displacement"}:
            return x[: self.dof][self.sensor_idx]
        if str(self.observation_type) in {"abs_acc_plus_input", "absolute_acceleration_plus_input"}:
            floor_acc = self.recover_absolute_acceleration(x, params)[self.sensor_idx]
            return torch.cat([floor_acc, x[-1].reshape(1)])
        return self.recover_absolute_acceleration(x, params)[self.sensor_idx]

    def recover_absolute_acceleration(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        raise NotImplementedError

    def recover_internal_force(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        raise NotImplementedError

    def _rk4_transition(self, x: torch.Tensor, params: TensorDict, dt: float) -> torch.Tensor:
        h = torch.as_tensor(float(dt), dtype=x.dtype, device=x.device)
        k1 = self.continuous_dynamics(x, params)
        k2 = self.continuous_dynamics(x + 0.5 * h * k1, params)
        k3 = self.continuous_dynamics(x + 0.5 * h * k2, params)
        k4 = self.continuous_dynamics(x + h * k3, params)
        return x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


@dataclass
class LinearShearDynamics(StructuralDynamicsBase):
    """Linear shear-building dynamics with exact or RK4 transition."""

    def state_dim(self) -> int:
        return 2 * self.dof + 1

    def _mck(self, params: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = params["m"].reshape(-1)
        k = params["k"].reshape(-1)
        c = params["c"].reshape(-1)
        b_mat = incidence_matrix_torch(self.dof, dtype=m.dtype, device=m.device)
        mass = torch.diag(m)
        stiffness = assemble_story_matrix(k, b_mat)
        damping = assemble_story_matrix(c, b_mat)
        return mass, damping, stiffness, b_mat

    def continuous_state_matrix(self, params: TensorDict) -> torch.Tensor:
        mass, damping, stiffness, _ = self._mck(params)
        minv_k = torch.linalg.solve(mass, stiffness)
        minv_c = torch.linalg.solve(mass, damping)
        n_state = self.state_dim()
        f_mat = torch.zeros((n_state, n_state), dtype=mass.dtype, device=mass.device)
        eye = torch.eye(self.dof, dtype=mass.dtype, device=mass.device)
        f_mat[: self.dof, self.dof : 2 * self.dof] = eye
        f_mat[self.dof : 2 * self.dof, : self.dof] = -minv_k
        f_mat[self.dof : 2 * self.dof, self.dof : 2 * self.dof] = -minv_c
        f_mat[self.dof : 2 * self.dof, -1] = -1.0
        return f_mat

    def observation_matrix(self, params: TensorDict) -> torch.Tensor:
        if str(self.observation_type) in {"disp", "displacement"}:
            h_full = torch.zeros(
                (self.dof, self.state_dim()),
                dtype=params["m"].dtype,
                device=params["m"].device,
            )
            h_full[:, : self.dof] = torch.eye(self.dof, dtype=h_full.dtype, device=h_full.device)
            return h_full[self.sensor_idx]
        mass, damping, stiffness, _ = self._mck(params)
        minv_k = torch.linalg.solve(mass, stiffness)
        minv_c = torch.linalg.solve(mass, damping)
        h_full = torch.zeros((self.dof, self.state_dim()), dtype=mass.dtype, device=mass.device)
        h_full[:, : self.dof] = -minv_k
        h_full[:, self.dof : 2 * self.dof] = -minv_c
        return h_full[self.sensor_idx]

    def discrete_matrix(self, params: TensorDict, dt: float) -> torch.Tensor:
        if self.integrator == "exact":
            return torch.matrix_exp(self.continuous_state_matrix(params) * float(dt))
        if self.integrator == "rk4":
            f_mat = self.continuous_state_matrix(params)
            eye = torch.eye(f_mat.shape[0], dtype=f_mat.dtype, device=f_mat.device)
            h = torch.as_tensor(float(dt), dtype=f_mat.dtype, device=f_mat.device)
            a = eye + h * f_mat + (h**2) * (f_mat @ f_mat) / 2.0
            a = a + (h**3) * (f_mat @ f_mat @ f_mat) / 6.0
            a = a + (h**4) * (f_mat @ f_mat @ f_mat @ f_mat) / 24.0
            return a
        raise ValueError(f"Unsupported linear integrator: {self.integrator}")

    def discrete_transition(self, x: torch.Tensor, params: TensorDict, dt: float) -> torch.Tensor:
        return self.discrete_matrix(params, dt) @ x

    def continuous_dynamics(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        return self.continuous_state_matrix(params) @ x

    def recover_absolute_acceleration(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        u = x[: self.dof]
        v = x[self.dof : 2 * self.dof]
        mass, damping, stiffness, _ = self._mck(params)
        return torch.linalg.solve(mass, -(damping @ v + stiffness @ u))

    def recover_internal_force(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        u = x[: self.dof]
        _, _, _, b_mat = self._mck(params)
        delta = b_mat @ u
        return params["k"].reshape(-1) * delta


@dataclass
class BoucWenShearDynamics(StructuralDynamicsBase):
    """Bouc-Wen nonlinear shear-building dynamics.

    The unknown ground acceleration is still represented as a random-walk state,
    so its deterministic derivative is zero.
    """

    a_bw: float = 1.0
    z_protect_limit: float | None = None
    z_protect_strength: float = 0.0

    def state_dim(self) -> int:
        return 3 * self.dof + 1

    def _mck(self, params: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = params["m"].reshape(-1)
        k = params["k"].reshape(-1)
        c = params["c"].reshape(-1)
        b_mat = incidence_matrix_torch(self.dof, dtype=m.dtype, device=m.device)
        mass = torch.diag(m)
        stiffness = assemble_story_matrix(k, b_mat)
        damping = assemble_story_matrix(c, b_mat)
        return mass, damping, stiffness, b_mat

    def _expanded_bw(self, params: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        k = params["k"].reshape(-1)
        n_story = k.numel()
        alpha = expand_story_value(params["alpha"], n_story).to(dtype=k.dtype, device=k.device)
        beta = expand_story_value(params["beta"], n_story).to(dtype=k.dtype, device=k.device)
        gamma = expand_story_value(params["gamma"], n_story).to(dtype=k.dtype, device=k.device)
        n_bw = expand_story_value(params["n_bw"], n_story).to(dtype=k.dtype, device=k.device)
        return alpha, beta, gamma, n_bw

    def split_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = x[: self.dof]
        v = x[self.dof : 2 * self.dof]
        z = x[2 * self.dof : 3 * self.dof]
        ag = x[-1]
        return u, v, z, ag

    def story_quantities(self, x: torch.Tensor, params: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, v, z, _ = self.split_state(x)
        _, _, _, b_mat = self._mck(params)
        delta = b_mat @ u
        delta_dot = b_mat @ v
        alpha, _, _, _ = self._expanded_bw(params)
        k = params["k"].reshape(-1)
        q = alpha * k * delta + (1.0 - alpha) * k * z
        return delta, delta_dot, q

    def continuous_dynamics(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        u, v, z, ag = self.split_state(x)
        mass, damping, _, b_mat = self._mck(params)
        delta = b_mat @ u
        delta_dot = b_mat @ v
        alpha, beta, gamma, n_bw = self._expanded_bw(params)
        k = params["k"].reshape(-1)

        q_story = alpha * k * delta + (1.0 - alpha) * k * z
        restoring = b_mat.T @ q_story
        du = v
        dv = torch.linalg.solve(mass, -(damping @ v + restoring)) - torch.ones_like(v) * ag

        abs_z = torch.sqrt(z * z + float(self.eps))
        abs_dv = torch.sqrt(delta_dot * delta_dot + float(self.eps))
        dz = (
            float(self.a_bw) * delta_dot
            - beta * abs_dv * torch.pow(abs_z, n_bw - 1.0) * z
            - gamma * delta_dot * torch.pow(abs_z, n_bw)
        )
        if self.z_protect_limit is not None and self.z_protect_strength > 0.0:
            limit = torch.as_tensor(float(self.z_protect_limit), dtype=x.dtype, device=x.device)
            excess = torch.nn.functional.softplus(abs_z - limit)
            dz = dz - float(self.z_protect_strength) * excess * z / abs_z
        dag = torch.zeros((), dtype=x.dtype, device=x.device)
        return torch.cat([du, dv, dz, dag.reshape(1)])

    def recover_absolute_acceleration(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        _, v, _, _ = self.split_state(x)
        mass, damping, _, b_mat = self._mck(params)
        _, _, q_story = self.story_quantities(x, params)
        return torch.linalg.solve(mass, -(damping @ v + b_mat.T @ q_story))

    def recover_internal_force(self, x: torch.Tensor, params: TensorDict) -> torch.Tensor:
        _, _, q_story = self.story_quantities(x, params)
        return q_story


def make_dynamics(config: Mapping[str, object], dof: int, sensor_idx: torch.Tensor) -> StructuralDynamicsBase:
    dyn_cfg = config.get("dynamics", {}) if isinstance(config, Mapping) else {}
    data_cfg = config.get("data", {}) if isinstance(config, Mapping) else {}
    model_type = str(dyn_cfg.get("model_type", "linear"))
    integrator = str(dyn_cfg.get("integrator", "exact" if model_type == "linear" else "rk4"))
    eps = float(dyn_cfg.get("eps", 1.0e-8))
    observation_type = str(data_cfg.get("observation_type", dyn_cfg.get("observation_type", "abs_acc")))
    if model_type == "linear":
        return LinearShearDynamics(
            dof=dof,
            sensor_idx=sensor_idx,
            integrator=integrator,
            eps=eps,
            observation_type=observation_type,
        )
    if model_type in {"bouc_wen", "boucwen"}:
        return BoucWenShearDynamics(
            dof=dof,
            sensor_idx=sensor_idx,
            integrator=integrator,
            eps=eps,
            observation_type=observation_type,
            a_bw=float(dyn_cfg.get("a_bw", 1.0)),
            z_protect_limit=dyn_cfg.get("z_protect_limit", None),
            z_protect_strength=float(dyn_cfg.get("z_protect_strength", 0.0)),
        )
    raise ValueError(f"Unsupported dynamics.model_type: {model_type}")
