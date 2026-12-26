"""Generate publication-ready graph and circuit method figures from source rules."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

from qgraph_xai.models import grid_adjacency


OUT = Path("figures")
OUT.mkdir(exist_ok=True)


def graph_figure() -> None:
    adjacency = grid_adjacency(7).numpy()
    binary = adjacency > 0
    assert binary.shape == (49, 49) and binary.sum() == 217
    fig, (graph_ax, matrix_ax) = plt.subplots(1, 2, figsize=(11.2, 5.2), gridspec_kw={"width_ratios": [1, 1.08]})
    for row in range(7):
        for col in range(7):
            if col < 6:
                graph_ax.plot([col, col + 1], [6 - row, 6 - row], color="#9aa9b3", lw=1.2, zorder=1)
            if row < 6:
                graph_ax.plot([col, col], [6 - row, 5 - row], color="#9aa9b3", lw=1.2, zorder=1)
    x = [col for row in range(7) for col in range(7)]
    y = [6 - row for row in range(7) for col in range(7)]
    graph_ax.scatter(x, y, s=82, facecolor="#186a88", edgecolor="white", linewidth=0.7, zorder=2)
    graph_ax.set_xlim(-0.55, 6.55)
    graph_ax.set_ylim(-0.55, 6.55)
    graph_ax.set_aspect("equal")
    graph_ax.axis("off")
    graph_ax.set_title("(a) 7 Ã— 7 spatial feature-region graph", fontsize=12, pad=12)
    graph_ax.text(3, -0.52, "Four-neighbour edges; one self-loop per node", ha="center", va="top", fontsize=9)
    image = matrix_ax.imshow(adjacency, cmap="Blues", interpolation="nearest", vmin=0, vmax=float(adjacency.max()))
    matrix_ax.set_title("(b) Symmetrically normalized adjacency", fontsize=12, pad=12)
    matrix_ax.set_xlabel("Destination node (row-major index)")
    matrix_ax.set_ylabel("Source node (row-major index)")
    ticks = [0, 7, 14, 21, 28, 35, 42, 48]
    matrix_ax.set_xticks(ticks)
    matrix_ax.set_yticks(ticks)
    matrix_ax.tick_params(labelsize=8)
    fig.colorbar(image, ax=matrix_ax, shrink=0.72, label="Normalized edge weight")
    fig.tight_layout()
    fig.savefig(OUT / "graph_construction.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "graph_construction.pdf", bbox_inches="tight")
    plt.close(fig)


def circuit_figure() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 4.8))
    y_positions = [3, 2, 1, 0]
    for q, y in enumerate(y_positions):
        ax.plot([0.15, 14.3], [y, y], color="#49535c", lw=1.3, zorder=0)
        ax.text(-0.08, y, f"q{q}", ha="right", va="center", fontsize=11)

    def box(x, y, label, color):
        width = 0.67 if len(label) <= 4 else 0.86
        patch = FancyBboxPatch((x - width / 2, y - 0.28), width, 0.56, boxstyle="round,pad=0.03,rounding_size=0.07", facecolor=color, edgecolor="#253747", lw=0.9, zorder=2)
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", fontsize=9, zorder=3)

    def cnot(x, control, target):
        yc, yt = y_positions[control], y_positions[target]
        ax.plot([x, x], [yc, yt], color="#174c6b", lw=1.4, zorder=1)
        ax.add_patch(Circle((x, yc), 0.075, color="#174c6b", zorder=3))
        ax.add_patch(Circle((x, yt), 0.16, facecolor="white", edgecolor="#174c6b", lw=1.3, zorder=3))
        ax.plot([x - 0.12, x + 0.12], [yt, yt], color="#174c6b", lw=1.2, zorder=4)
        ax.plot([x, x], [yt - 0.12, yt + 0.12], color="#174c6b", lw=1.2, zorder=4)

    for q, y in enumerate(y_positions):
        box(0.75, y, f"RY(x{q})", "#d5eaf2")
    for layer, offset in enumerate((1.75, 7.75), start=1):
        for q, y in enumerate(y_positions):
            box(offset, y, f"RY Î¸{layer}{q}", "#f8e4b4")
            box(offset + 0.82, y, f"RZ Ï†{layer}{q}", "#f8e4b4")
        for step, pair in enumerate(((0, 1), (1, 2), (2, 3), (3, 0))):
            cnot(offset + 1.72 + step * 0.77, *pair)
    for q, y in enumerate(y_positions):
        box(13.05, y, "âŸ¨ZâŸ©", "#dbead5")
    ax.annotate("Layer 1: trainable rotations + CNOT ring", xy=(4.0, 3.55), ha="center", fontsize=10)
    ax.annotate("Layer 2: trainable rotations + CNOT ring", xy=(10.0, 3.55), ha="center", fontsize=10)
    ax.text(13.85, 1.5, "â†’ 4 values\nâ†’ 8 logits", ha="left", va="center", fontsize=10)
    ax.set_xlim(-0.35, 15.0)
    ax.set_ylim(-0.5, 3.95)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "four_qubit_circuit.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "four_qubit_circuit.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    graph_figure()
    circuit_figure()
    print("Generated graph_construction and four_qubit_circuit PNG/PDF figures")


