"""Small plotting utilities for experiment artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_basic_plots(out_dir: Path, data: dict, recovered: dict, training_rows: list[dict], params: dict) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    time = data["time"]

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=600)
        fig.savefig(fig_dir / f"{name}.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(time, data["input"], label="true", linewidth=1.0)
    ax.plot(time, recovered["input"], label="recovered", linewidth=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ground acceleration")
    ax.legend()
    save(fig, "ground_input_recovery")

    floor = min(0, data["abs_acc"].shape[1] - 1)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(time, data["abs_acc"][:, floor], label="true", linewidth=1.0)
    ax.plot(time, recovered["abs_acc"][:, floor], label="recovered", linewidth=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Abs. acc. floor {floor + 1}")
    ax.legend()
    save(fig, "absolute_acceleration_floor1")

    fig, ax = plt.subplots(figsize=(7, 3))
    idx = np.arange(1, len(params["m"]) + 1)
    ax.plot(idx, params["m"], marker="o", label="m")
    ax2 = ax.twinx()
    ax2.plot(idx, params["k"], marker="s", color="tab:orange", label="k")
    ax.set_xlabel("Floor")
    ax.set_ylabel("Mass")
    ax2.set_ylabel("Stiffness")
    save(fig, "identified_m_k")

    if training_rows:
        losses = [row.get("loss", np.nan) for row in training_rows]
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(np.arange(1, len(losses) + 1), losses, marker="o", linewidth=1.0)
        ax.set_xlabel("Logged step")
        ax.set_ylabel("Loss")
        save(fig, "loss_curve")

    if "story_force" in data and np.max(np.abs(data["story_force"])) > 0:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(data["disp"][:, 0], data["story_force"][:, 0], label="true", linewidth=1.0)
        ax.plot(recovered["disp"][:, 0], recovered["story_force"][:, 0], label="recovered", linewidth=1.0)
        ax.set_xlabel("Displacement floor 1")
        ax.set_ylabel("Story force 1")
        ax.legend()
        save(fig, "hysteresis_loop_floor1")
