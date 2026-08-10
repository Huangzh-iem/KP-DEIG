# Code structure

The package separates structural parameterization, state-space dynamics,
filtering, and optimization so that each numerical component can be tested
independently.

## Data flow

```mermaid
flowchart LR
    Y["Sparse noisy responses"] --> F["Differentiable KF / EKF"]
    G["Typed node-edge GNN"] --> P["Positive M, C, K and Bouc-Wen parameters"]
    P --> D["Structural state-space dynamics"]
    D --> F
    F --> I["Innovation objective"]
    I --> G
    F --> S["RTS smoother"]
    S --> O["Responses and unknown input"]
```

## Module summary

| Module | Responsibility |
|---|---|
| `graph_transformer.py` | Encodes floor nodes and story edges using topology- and physics-aware message passing. |
| `parameters.py` | Maps unconstrained network outputs to bounded positive physical parameters and defines regularization. |
| `dynamics.py` | Builds linear or Bouc-Wen augmented-state transition and observation models. |
| `filters.py` | Runs differentiable KF/EKF recursions and RTS backward smoothing. |
| `robust.py` | Provides innovation whitening, correntropy loss, and adaptive observation covariance. |
| `training.py` | Evaluates innovation losses on full records or cached short windows. |
| `posterior_input_refinement.py` | Refines the smoothed unknown input using transition consistency. |
| `residual_graph_parameterizer.py` | Builds response-informed residual graph corrections. |
| `rollout_consistency.py` | Adds multistep state-transition consistency diagnostics and losses. |
| `diagnostics.py` | Computes NIS and filter-consistency diagnostics. |
| `metrics.py` | Computes response, excitation, and parameter recovery metrics. |
| `data.py` | Supplies generic simulation, input loading, sensor selection, and noise injection. |

## Parameter graph

For an (n\)-DOF shear building, floor nodes represent lumped masses and story
edges represent stiffness and damping. The incidence matrix is used both by the
graph message-passing paths and by the physical matrix assembly,

\[
K=B^{\mathsf T}\operatorname{diag}(k)B,\qquad
C=B^{\mathsf T}\operatorname{diag}(c)B.
\]

Bounded log-scale corrections guarantee positive identified parameters. The
same interface supplies global or story-wise Bouc-Wen parameters for nonlinear
filtering.

## Training path

The default training path alternates between a detached full-record filter
cache and differentiable short-window filtering. The optimizer updates the GNN
from the normalized innovation objective plus structural priors. Final states
and the unknown excitation are obtained by a full filter pass followed by RTS
smoothing.
