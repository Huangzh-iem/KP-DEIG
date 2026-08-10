# KP-DEIG

Source code for KP-DEIG, a graph-neural-network-assisted Kalman filtering
method for joint structural inversion. It combines a typed node-edge graph
parameter generator with differentiable KF/EKF filtering and RTS smoothing to
identify structural parameters while reconstructing unmeasured responses and
unknown base excitation.

## Package layout

```text
kp_deig/
|-- graph_transformer.py
|-- parameters.py
|-- dynamics.py
|-- filters.py
|-- robust.py
|-- training.py
|-- posterior_input_refinement.py
|-- residual_graph_parameterizer.py
|-- rollout_consistency.py
|-- diagnostics.py
|-- metrics.py
|-- data.py
`-- plotting.py
```

## Main components

| Module | Role |
|---|---|
| `graph_transformer` | Typed floor-node/story-edge graph transformer for positive mass, stiffness, and damping parameters. |
| `parameters` | Structural and Bouc-Wen parameter mappings, bounds, priors, and parameter freezing. |
| `dynamics` | Linear shear-building and Bouc-Wen state-space dynamics. |
| `filters` | Differentiable KF/EKF, robust innovation handling, and RTS smoothing. |
| `training` | Full-history and windowed innovation objectives with cache refresh. |
| `posterior_input_refinement` | Optional posterior correction of the recovered excitation. |
| `diagnostics` / `metrics` | NIS checks and response, input, and parameter metrics. |
| `data` | Generic forward simulation, recorded-motion loading, and observation-noise utilities. |

The implementation uses plain PyTorch and does not require PyTorch Geometric or
DGL.

## Installation

```bash
git clone <repository-url>
cd KP-DEIG
python -m pip install -e .
```

Check the installation:

```bash
python -c "import kp_deig; print(kp_deig.__version__)"
```

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

