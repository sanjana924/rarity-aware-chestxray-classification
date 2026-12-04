import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#52514e", "#2f9e6e"
GPUS = [1, 2, 4, 8]
OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
REPO = os.path.join(os.environ["SCRATCH"], "rarity-aware-chestxray-classification", "ddp_rarity_sampling")

df = pd.read_csv("results/final_table_all.csv")
key = "config" if "config" in df.columns else df.columns[0]
df = df.set_index(key)


def col(name, std=False):
    return [c for c in df.columns if name in c and ("std" in c) == std][0]


def get(config, name):
    m = df.loc[config, col(name)]
    s = df.loc[config, col(name, True)]
    return m, 0 if pd.isna(s) else s


def gpu_plot(name, ylabel, fname):
    fig, ax = plt.subplots(figsize=(6, 4))
    for sampler, color, shift in [("default", BLUE, -0.08), ("rarity", ORANGE, 0.08)]:
        x, y, e = [], [], []
        for i, n in enumerate(GPUS):
            m, s = get(f"{n}gpu_{sampler}", name)
            x.append(i + shift)
            y.append(m)
            e.append(s)
        ax.errorbar(x, y, yerr=e, fmt="o-", color=color, capsize=4, label=sampler)
    ax.set_xticks(range(len(GPUS)))
    ax.set_xticklabels([f"{n} GPU" for n in GPUS])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=200)
    plt.close(fig)


gpu_plot("test_mean_auroc", "Test mean AUROC", "auroc_by_gpu.png")
gpu_plot("test_rare_auroc", "Test rare AUROC", "rare_auroc_by_gpu.png")
gpu_plot("test_rare_f1", "Test rare F1", "rare_f1_by_gpu.png")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(GPUS, GPUS, "--", color=GRAY, label="ideal")
for sampler, color in [("default", BLUE), ("rarity", ORANGE)]:
    base = get(f"1gpu_{sampler}", "train_seconds")[0]
    ax.plot(GPUS, [base / get(f"{n}gpu_{sampler}", "train_seconds")[0] for n in GPUS], "o-", color=color, label=f"{sampler} (64 per GPU)")
base = get("1gpu_default", "train_seconds")[0]
fixed = ["1gpu_default", "2gpu_default_bs128_none", "4gpu_default_none", "8gpu_default_bs32_none"]
ax.plot(GPUS, [base / get(c, "train_seconds")[0] for c in fixed], "o-", color=GREEN, label="fixed global batch 256")
ax.set_xticks(GPUS)
ax.set_xlabel("GPUs")
ax.set_ylabel("Speedup over 1 GPU")
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/speedup.png", dpi=200)
plt.close(fig)

configs = ["1gpu_default", "1gpu_rarity_rpb4", "1gpu_rarity", "1gpu_rarity_rpb16"]
labels = ["default", "RPB 4", "RPB 8", "RPB 16"]
colors = [BLUE, ORANGE, ORANGE, ORANGE]
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, name, ylabel in [(axes[0], "test_mean_auroc", "Test mean AUROC"), (axes[1], "test_rare_f1", "Test rare F1")]:
    for i, (c, color) in enumerate(zip(configs, colors)):
        m, s = get(c, name)
        ax.errorbar(i, m, yerr=s, fmt="o", color=color, capsize=4)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/sampler_ratio.png", dpi=200)
plt.close(fig)

e = pd.read_csv(os.path.join(REPO, "results", "epoch_test_history_1gpu.csv"))
peak = e["val_auroc"].idxmax()
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(e["epoch"], e["val_auroc"], "o-", color=BLUE)
ax.plot(e["epoch"][peak], e["val_auroc"][peak], "o", color=ORANGE, markersize=9)
ax.annotate(f"peak {e['val_auroc'][peak]:.3f} (epoch {int(e['epoch'][peak])})", (e["epoch"][peak], e["val_auroc"][peak]), xytext=(8.5, e["val_auroc"][peak]), va="center", color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
ax.set_ylim(top=e["val_auroc"].max() + 0.008)
ax.axvline(8, linestyle="--", color=GRAY)
ax.text(8.3, e["val_auroc"].min(), "8 epochs used", color=GRAY)
ax.set_xticks(e["epoch"])
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation AUROC")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/epoch_test.png", dpi=200)
plt.close(fig)
print("Saved figures to", OUT)
