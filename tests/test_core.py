from __future__ import annotations

import unittest

import torch

from kp_deig.data import generate_dataset
from kp_deig.dynamics import LinearShearDynamics
from kp_deig.filters import DifferentiableEKF, DifferentiableKF, observation_noise_from_data, process_noise_matrix
from kp_deig.parameters import make_graph_identifier
from kp_deig.training import filter_loss, refresh_filter_cache, tensor_observations

from common import direct_identifier, small_config, tensor_params


class CoreMethodTests(unittest.TestCase):
    def test_graph_parameters_are_positive_and_bounded(self) -> None:
        cfg = small_config("bouc_wen")
        identifier = make_graph_identifier(cfg)
        values = identifier.values()
        for key in ("m", "k", "c", "alpha", "beta", "gamma", "n_bw"):
            self.assertTrue(torch.all(torch.isfinite(values[key])).item())
            self.assertTrue(torch.all(values[key] > 0.0).item())
        self.assertEqual(tuple(values["m"].shape), (3,))
        self.assertGreater(values["n_bw"].item(), 1.0)

    def test_linear_kf_matches_ekf_path(self) -> None:
        dtype = torch.float64
        dynamics = LinearShearDynamics(dof=2, sensor_idx=torch.tensor([0, 1]), integrator="exact")
        params = tensor_params(dtype)
        y = torch.zeros((8, 2), dtype=dtype)
        q_mat = process_noise_matrix(
            dynamics,
            q_u=1.0e-11,
            q_v=1.0e-7,
            q_z=1.0e-7,
            q_ag=0.05,
            dtype=dtype,
            device=y.device,
        )
        r_mat = observation_noise_from_data(y + 1.0e-3, 1.0, noise_ratio=0.02)
        kf = DifferentiableKF(covariance_jitter=1.0e-10).run(dynamics, params, y, 0.01, q_mat=q_mat, r_mat=r_mat)
        ekf = DifferentiableEKF(covariance_jitter=1.0e-10).run(dynamics, params, y, 0.01, q_mat=q_mat, r_mat=r_mat)
        self.assertLess(torch.max(torch.abs(kf.x_filt - ekf.x_filt)).item(), 1.0e-9)
        self.assertLess(torch.max(torch.abs(kf.p_filt - ekf.p_filt)).item(), 1.0e-7)

    def test_nonlinear_filter_cache_contains_hysteretic_state(self) -> None:
        cfg = small_config("bouc_wen")
        data, noisy, sensors = generate_dataset(cfg)
        observations = tensor_observations(noisy)
        cache_x, cache_p = refresh_filter_cache(
            direct_identifier(3), observations, float(data["time"][1] - data["time"][0]), sensors, cfg
        )
        self.assertEqual(cache_x.shape[1], 10)
        self.assertEqual(cache_p.shape[1:], (10, 10))
        self.assertTrue(torch.all(torch.isfinite(cache_x)).item())

    def test_filter_loss_backpropagates_to_graph(self) -> None:
        cfg = small_config("linear")
        data, noisy, sensors = generate_dataset(cfg)
        observations = tensor_observations(noisy)
        identifier = make_graph_identifier(cfg)
        loss, _, _ = filter_loss(identifier, observations, 0.01, sensors, cfg)
        loss.backward()
        gradients = [p.grad for p in identifier.parameters() if p.requires_grad and p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.all(torch.isfinite(grad)).item() for grad in gradients))


if __name__ == "__main__":
    unittest.main()
