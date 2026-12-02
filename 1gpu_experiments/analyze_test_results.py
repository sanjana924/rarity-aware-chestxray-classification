
from pathlib import Path
import pandas as pd

# Locate the shared final test-set evaluation files
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "ddp_rarity_sampling" / "results" / "final_eval"
OUTPUT = ROOT / "1gpu_experiments" / "analysis_results"
OUTPUT.mkdir(exist_ok=True)

RARE_DISEASES = ["Edema", "Fibrosis", "Pneumonia", "Hernia"]
records = []

# Read all 40 main-grid evaluations (4 GPU counts x 2 samplers x 5 seeds)
for gpu in [1, 2, 4, 8]:
    for sampler in ["default", "rarity"]:
        for seed in range(5):
            filename = f"test_metrics_{gpu}gpu_{sampler}_seed{seed}.csv"
            path = RESULTS / filename

            if not path.exists():
                raise FileNotFoundError(f"Missing evaluation: {path}")

            df = pd.read_csv(path)

            for disease in RARE_DISEASES:
                row = df.loc[df["disease"] == disease]

                if len(row) != 1:
                    raise ValueError(f"Missing/duplicate {disease} in {filename}")

                records.append({
                    "gpu": gpu,
                    "sampler": sampler,
                    "seed": seed,
                    "disease": disease,
                    "auroc": float(row.iloc[0]["auroc"]),
                    "f1": float(row.iloc[0]["f1"]),
                })

raw = pd.DataFrame(records)

# Calculate mean and sample standard deviation across the five seeds
summary = (
    raw.groupby(["gpu", "sampler", "disease"], as_index=False)
    .agg(
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        seeds=("seed", "nunique"),
    )
)

# Compare rarity-aware sampling against default sampling
default = summary[summary["sampler"] == "default"]
rarity = summary[summary["sampler"] == "rarity"]

comparison = default.merge(
    rarity,
    on=["gpu", "disease"],
    suffixes=("_default", "_rarity"),
)

comparison["auroc_change"] = (
    comparison["auroc_mean_rarity"] - comparison["auroc_mean_default"]
)
comparison["f1_change"] = (
    comparison["f1_mean_rarity"] - comparison["f1_mean_default"]
)

# Save tables for the report and README
raw.to_csv(OUTPUT / "rare_disease_raw.csv", index=False)
summary.to_csv(OUTPUT / "rare_disease_summary.csv", index=False)
comparison.to_csv(OUTPUT / "rare_disease_comparison.csv", index=False)

print("\nSUCCESS: All 40 main-grid test evaluations processed.")
print(f"Rare-disease records: {len(raw)}")
print(f"Summary rows: {len(summary)}")
print("\nMean F1 change (rarity-aware minus default):")
print(
    comparison[["gpu", "disease", "f1_change"]]
    .to_string(index=False, float_format=lambda x: f"{x:+.4f}")
)
print(f"\nSaved results to: {OUTPUT}")


# Compare single-GPU sampler ratios using all five test-set seeds
ratio_configs = {
    "Default": "1gpu_default",
    "RPB 4": "1gpu_rarity_rpb4",
    "RPB 8": "1gpu_rarity",
    "RPB 16": "1gpu_rarity_rpb16",
}

ratio_records = []

for label, config in ratio_configs.items():
    for seed in range(5):
        path = RESULTS / f"test_metrics_{config}_seed{seed}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing evaluation: {path}")

        df = pd.read_csv(path)

        if len(df) != 14:
            raise ValueError(f"Expected 14 diseases in {path.name}")

        rare = df[df["disease"].isin(RARE_DISEASES)]

        if len(rare) != 4:
            raise ValueError(f"Expected four rare diseases in {path.name}")

        ratio_records.append({
            "sampler": label,
            "seed": seed,
            "overall_auroc": df["auroc"].mean(),
            "rare_auroc": rare["auroc"].mean(),
            "overall_f1": df["f1"].mean(),
            "rare_f1": rare["f1"].mean(),
        })

ratio_raw = pd.DataFrame(ratio_records)

ratio_summary = (
    ratio_raw.groupby("sampler", as_index=False, sort=False)
    .agg(
        overall_auroc_mean=("overall_auroc", "mean"),
        overall_auroc_std=("overall_auroc", "std"),
        rare_auroc_mean=("rare_auroc", "mean"),
        rare_auroc_std=("rare_auroc", "std"),
        overall_f1_mean=("overall_f1", "mean"),
        overall_f1_std=("overall_f1", "std"),
        rare_f1_mean=("rare_f1", "mean"),
        rare_f1_std=("rare_f1", "std"),
        seeds=("seed", "nunique"),
    )
)

ratio_raw.to_csv(OUTPUT / "sampler_ratio_raw.csv", index=False)
ratio_summary.to_csv(OUTPUT / "sampler_ratio_summary.csv", index=False)

print("\nSUCCESS: Sampler-ratio analysis complete.")
print(
    ratio_summary[
        ["sampler", "overall_auroc_mean", "rare_auroc_mean", "rare_f1_mean"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
)
