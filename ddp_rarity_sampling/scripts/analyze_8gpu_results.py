import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final_8gpu_eval"
OUTPUT = ROOT / "results" / "final_8gpu_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLERS = ["default", "rarity"]
SEEDS = range(5)
RARE_DISEASES = {"Edema", "Fibrosis", "Hernia", "Pneumonia"}

SUMMARY_METRICS = [
    "mean_auroc",
    "mean_auprc",
    "mean_precision",
    "mean_recall",
    "mean_f1",
    "mean_specificity",
    "mean_accuracy",
    "rare_auroc",
    "rare_f1",
]

DISEASE_METRICS = [
    "auroc",
    "auprc",
    "precision",
    "recall",
    "f1",
    "specificity",
    "accuracy",
]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(default, rarity):
    d_mean = statistics.mean(default)
    r_mean = statistics.mean(rarity)
    difference = r_mean - d_mean

    return {
        "default_mean": d_mean,
        "default_std": statistics.stdev(default),
        "rarity_mean": r_mean,
        "rarity_std": statistics.stdev(rarity),
        "difference": difference,
        "percent_change": (
            100 * difference / d_mean if d_mean != 0 else ""
        ),
    }


def write_csv(filename, rows):
    with (OUTPUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Overall performance across five seeds
summary = read_csv(RESULTS / "test_summary.csv")
models = {row["model"]: row for row in summary}

expected = {
    f"8gpu_{sampler}_seed{seed}"
    for sampler in SAMPLERS
    for seed in SEEDS
}

assert len(summary) == 10
assert set(models) == expected, "Missing or unexpected models"

overall = []

for metric in SUMMARY_METRICS:
    default = [
        float(models[f"8gpu_default_seed{s}"][metric])
        for s in SEEDS
    ]
    rarity = [
        float(models[f"8gpu_rarity_seed{s}"][metric])
        for s in SEEDS
    ]

    overall.append({
        "metric": metric,
        **compare(default, rarity),
    })

write_csv("overall_comparison.csv", overall)


# Individual disease performance
disease_data = {}

for sampler in SAMPLERS:
    for seed in SEEDS:
        filename = f"test_metrics_8gpu_{sampler}_seed{seed}.csv"
        rows = read_csv(RESULTS / filename)

        assert len(rows) == 14, f"Unexpected disease count: {filename}"

        disease_data[sampler, seed] = {
            row["disease"]: row for row in rows
        }

diseases = sorted(disease_data["default", 0])

for data in disease_data.values():
    assert set(data) == set(diseases), "Disease labels differ"

assert RARE_DISEASES.issubset(diseases)

per_disease = []

for disease in diseases:
    for metric in DISEASE_METRICS:
        default = [
            float(disease_data["default", s][disease][metric])
            for s in SEEDS
        ]
        rarity = [
            float(disease_data["rarity", s][disease][metric])
            for s in SEEDS
        ]

        per_disease.append({
            "disease": disease,
            "metric": metric,
            **compare(default, rarity),
        })

write_csv("per_disease_comparison.csv", per_disease)

rare = [
    row for row in per_disease
    if row["disease"] in RARE_DISEASES
]

write_csv("rare_disease_comparison.csv", rare)


# Display overall results
print("\nFINAL 8-GPU RESULTS (5 seeds per sampler)")
print("-" * 85)

for row in overall:
    print(
        f"{row['metric']:20s} "
        f"Default: {row['default_mean']:.4f} "
        f"+/- {row['default_std']:.4f} | "
        f"Rarity: {row['rarity_mean']:.4f} "
        f"+/- {row['rarity_std']:.4f} | "
        f"Change: {row['percent_change']:+.2f}%"
    )

print("\nRARE DISEASE F1 COMPARISON")
print("-" * 85)

for row in rare:
    if row["metric"] == "f1":
        print(
            f"{row['disease']:15s} "
            f"Default: {row['default_mean']:.4f} | "
            f"Rarity: {row['rarity_mean']:.4f} | "
            f"Change: {row['percent_change']:+.2f}%"
        )

print(f"\nResults saved to: {OUTPUT}")
