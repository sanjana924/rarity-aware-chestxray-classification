import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "results" / "final_8gpu_analysis"
OUTPUT = DATA / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

def read_csv(filename):
    with open(DATA / filename, newline="") as f:
        return list(csv.DictReader(f))

overall = read_csv("overall_comparison.csv")
rare = read_csv("rare_disease_comparison.csv")
diseases = read_csv("per_disease_comparison.csv")

def comparison_plot(rows, labels, title, ylabel, filename):
    x = np.arange(len(rows))
    width = 0.36

    default = [float(r["default_mean"]) for r in rows]
    rarity = [float(r["rarity_mean"]) for r in rows]
    default_std = [float(r["default_std"]) for r in rows]
    rarity_std = [float(r["rarity_std"]) for r in rows]

    fig, ax = plt.subplots(
        figsize=(max(8, len(rows) * 1.05), 5.5)
    )

    ax.bar(
        x - width / 2, default, width,
        yerr=default_std, capsize=4,
        label="Default sampling", color="#4472C4"
    )

    ax.bar(
        x + width / 2, rarity, width,
        yerr=rarity_std, capsize=4,
        label="Rarity-aware sampling", color="#ED7D31"
    )

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels, rotation=35 if len(rows) > 5 else 0,
        ha="right" if len(rows) > 5 else "center"
    )
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.text(
        0.5, 0.01,
        "Mean ± standard deviation across five seeds",
        ha="center", fontsize=9
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUTPUT / filename, dpi=300)
    plt.close(fig)

# Graph 1: Overall performance
rows = [r for r in overall if r["metric"].startswith("mean_")]

comparison_plot(
    rows,
    [r["metric"].replace("mean_", "").upper() for r in rows],
    "8-GPU Overall Test Performance",
    "Metric score",
    "01_overall_performance.png"
)

# Graph 2: Aggregate rare disease performance
rows = [r for r in overall if r["metric"].startswith("rare_")]

comparison_plot(
    rows,
    [r["metric"].replace("_", " ").upper() for r in rows],
    "8-GPU Aggregate Rare Disease Performance",
    "Metric score",
    "02_rare_disease_performance.png"
)

# Graph 3: Individual rare disease F1
rare_f1 = [r for r in rare if r["metric"].lower() == "f1"]

comparison_plot(
    rare_f1,
    [r["disease"] for r in rare_f1],
    "F1-Score Comparison for Rare Diseases",
    "F1-score",
    "03_rare_disease_f1.png"
)

# Graph 4: Relative percentage change
labels = [r["disease"] for r in rare_f1]
changes = [float(r["percent_change"]) for r in rare_f1]

fig, ax = plt.subplots(figsize=(8, 5.5))

bars = ax.bar(
    labels, changes,
    color=["#2E8B57" if v >= 0 else "#C0504D" for v in changes]
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Relative Change in Rare Disease F1-Score",
             fontweight="bold")
ax.set_ylabel("Relative change (%)")
ax.bar_label(bars, fmt="%+.2f%%", padding=4)
ax.margins(y=0.15)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(OUTPUT / "04_rare_f1_percent_change.png", dpi=300)
plt.close(fig)

# Graph 5: F1 across all 14 diseases
all_f1 = [r for r in diseases if r["metric"].lower() == "f1"]

comparison_plot(
    all_f1,
    [r["disease"].replace("_", " ") for r in all_f1],
    "F1-Score Comparison Across All 14 Diseases",
    "F1-score",
    "05_all_disease_f1.png"
)

print("\nAll five graphs generated successfully.")
print(f"Figures saved to: {OUTPUT}")

for path in sorted(OUTPUT.glob("*.png")):
    print(path.name)
