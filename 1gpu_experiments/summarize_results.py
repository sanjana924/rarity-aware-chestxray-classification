
import csv
from pathlib import Path
from statistics import mean, stdev

results_dir = Path(__file__).parent / "results"

configs = {
    "Default": "default",
    "RPB4": "rarity_rpb4",
    "RPB8": "rarity",
    "RPB16": "rarity_rpb16",
}

total_gpu_hours = 0.0

for name, tag in configs.items():
    best_aurocs = []
    gpu_hours = []

    for seed in range(5):
        path = results_dir / f"history_1gpu_{tag}_seed{seed}.csv"

        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))

        best_aurocs.append(max(float(r["val_auroc"]) for r in rows))
        gpu_hours.append(sum(float(r["gpu_hours"]) for r in rows))

    total_gpu_hours += sum(gpu_hours)

    print(f"\n{name}")
    print(f"  Best AUROC by seed: {[round(x, 4) for x in best_aurocs]}")
    print(f"  Mean best AUROC: {mean(best_aurocs):.4f}")
    print(f"  AUROC standard deviation: {stdev(best_aurocs):.4f}")
    print(f"  Training GPU-hours: {sum(gpu_hours):.4f}")

print(f"\nTOTAL TRAINING GPU-HOURS: {total_gpu_hours:.4f}")

# Calculate mean validation AUROC for each rare disease across 5 seeds

rare_diseases = [
    "Hernia",
    "Pneumonia",
    "Fibrosis",
    "Edema",
    "Emphysema",
]

print("\nMEAN PER-DISEASE VALIDATION AUROC (5 SEEDS)")

# Print the table header
print(f"{'Disease':<20}", end="")
for name in configs:
    print(f"{name:>12}", end="")
print()

# Calculate each disease's mean AUROC for each configuration
for disease in rare_diseases:
    print(f"{disease:<20}", end="")

    for name, tag in configs.items():
        aucs = []

        for seed in range(5):
            path = results_dir / f"validation_auc_1gpu_{tag}_seed{seed}.csv"

            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))

            # Find the AUROC corresponding to this disease
            for row in rows:
                if row["disease"] == disease:
                    aucs.append(float(row["auroc"]))
                    break

        # Average the disease's AUROC across all 5 seeds
        print(f"{mean(aucs):>12.4f}", end="")

    print()