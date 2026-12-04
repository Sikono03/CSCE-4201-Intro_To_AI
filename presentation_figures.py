"""Export editable vector artwork and high-resolution figures for the talk."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parent
INK = "#172b3b"
ACCENT = "#08786e"
PALE = "#e8f4f0"
LINE = "#a9bbc2"


def export(fig, name):
    output = ROOT / "results/presentation"
    output.mkdir(parents=True, exist_ok=True)
    svg = output / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    # Matplotlib leaves trailing spaces on wrapped SVG path coordinates.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    fig.savefig(output / f"{name}.png", dpi=180)
    plt.close(fig)


def canvas(width=12, height=4):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.035, right=0.97, top=0.95, bottom=0.08)
    ax.set(xlim=(0, 12), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, detail, emphasis=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=PALE if emphasis else "white",
                           edgecolor=ACCENT if emphasis else LINE, linewidth=1.3))
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
            fontsize=13, color=INK, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.33, detail, ha="center", va="center",
            fontsize=10, color=INK, linespacing=1.35)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.5, color=ACCENT, shrinkA=0, shrinkB=0))


def live_pipeline():
    fig, ax = canvas(height=4.35)
    ax.text(0, 4.05, "Two models share one webcam pipeline", fontsize=23, color=INK, fontweight="bold")
    ax.text(0, 3.65, "Both presets consume a 30-frame window of 225 normalized landmark coordinates per frame.",
            fontsize=12, color=INK)
    for x, title, detail in (
        (0, "Video frame", "Webcam or local replay"),
        (2.5, "MediaPipe Holistic", "Pose, left hand, right hand"),
        (5, "Normalization", "Shoulder center and scale"),
    ):
        box(ax, x, 1.43, 2.2, 1.0, title, detail)
    arrow(ax, (2.2, 1.93), (2.5, 1.93))
    arrow(ax, (4.7, 1.93), (5, 1.93))
    box(ax, 7.55, 2.35, 2.0, 0.95, "Original LSTM", "14 output classes")
    box(ax, 7.55, 0.61, 2.0, 0.95, "Improved BiLSTM", "5 output classes", True)
    ax.plot([7.2, 7.38, 7.38], [1.93, 1.93, 2.825], color=ACCENT, lw=1.5)
    ax.plot([7.38, 7.38], [1.93, 1.085], color=ACCENT, lw=1.5)
    arrow(ax, (7.38, 2.825), (7.55, 2.825))
    arrow(ax, (7.38, 1.085), (7.55, 1.085))
    box(ax, 9.9, 1.43, 2.1, 1.0, "Stable glosses", "Raw signs plus optional\nEnglish refinement")
    ax.plot([9.55, 9.72, 9.72, 9.55], [2.825, 2.825, 1.085, 1.085], color=ACCENT, lw=1.5)
    arrow(ax, (9.72, 1.93), (9.9, 1.93))
    export(fig, "live_pipeline")


def bilstm_architecture():
    fig, ax = canvas(height=3.65)
    ax.text(0, 3.4, "The five-class model learns handshape and motion", fontsize=23, color=INK, fontweight="bold")
    ax.text(0, 3.0, "The BiLSTM reads the current window in both directions. The model has 29,701 parameters.",
            fontsize=12, color=INK)
    stages = (
        (0, 2.25, "Landmark window", "30 × 225 input"),
        (2.47, 2.5, "Hand features", "Palm-scale handshape\nWrist position and velocity"),
        (5.19, 2.12, "BiLSTM", "32 units in each direction\nafter frame projection"),
        (7.53, 2.0, "Pooling", "Masked average\nand 0.35 dropout"),
        (9.75, 2.25, "Softmax", "Five ordered gloss scores"),
    )
    for i, (x, w, title, detail) in enumerate(stages):
        box(ax, x, 1.05, w, 1.40, title, detail, emphasis=i == 2)
        if i + 1 < len(stages):
            arrow(ax, (x + w, 1.75), (stages[i + 1][0], 1.75))
    export(fig, "bilstm_architecture")


def accuracy_chart():
    data = json.loads((ROOT / "results/citizen/metrics.json").read_text())
    ordered = [
        ("Validation-selected BiLSTM", data["selected"], ACCENT),
        ("Nearest centroid", data["nearest_centroid"], "#587282"),
        ("Original LSTM, restricted labels", data["original_projected_to_benchmark_classes"], "#8797a2"),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.1))
    fig.subplots_adjust(left=0.37, right=0.97, bottom=0.17, top=0.73)
    fig.text(0.03, 0.89, "Accuracy on the same five-sign test set", color=INK, fontsize=21, weight="bold")
    fig.text(0.03, 0.79, "ASL Citizen, 59 recordings from 11 held-out signers", color=INK, fontsize=12)
    ax.barh(range(len(ordered)), [100 * item[1]["accuracy"] for item in ordered],
            color=[item[2] for item in ordered], height=0.54)
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), yticks=range(len(ordered)), yticklabels=[item[0] for item in ordered],
           xticks=range(0, 101, 20), xticklabels=[f"{tick}%" for tick in range(0, 101, 20)])
    ax.tick_params(axis="both", length=0, labelsize=11, colors=INK)
    for index, (_, row, _) in enumerate(ordered):
        value = row["accuracy"] * 100
        ax.text(value - 1.2 if index == 0 else value + 1.8, index,
                f"{value:.2f}% ({row['correct']}/{row['samples']})",
                ha="right" if index == 0 else "left", va="center", fontsize=11,
                color="white" if index == 0 else INK, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    export(fig, "same_test_accuracy")


def training_curves():
    root = ROOT / "results/citizen"
    history = json.loads((root / "selected_history.json").read_text())
    selection = json.loads((root / "validation.json").read_text())
    best = next(row["checkpoint_epoch"] for row in selection["comparison"] if row["name"] == selection["winner"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    fig.suptitle("BiLSTM training and validation", color=INK, fontsize=21, fontweight="bold")
    for ax, key, name in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label="Training", color="#587282", lw=2)
        ax.plot(epochs, history[f"val_{key}"], label="Validation", color=ACCENT, lw=2)
        ax.axvline(best, color="#9b5b32", lw=1.2, linestyle="--", label=f"Saved epoch {best}")
        ax.set(xlabel="Epoch", title=name)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper center", frameon=False)
    export(fig, "bilstm_learning_curves")


if __name__ == "__main__":
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "csce4201", "font.family": "DejaVu Sans"})
    live_pipeline()
    bilstm_architecture()
    accuracy_chart()
    training_curves()
