import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np

TEST_COLS = ["mean_auroc", "rare_auroc", "mean_f1", "rare_f1", "mean_auprc", "mean_precision", "mean_recall"]


def mean_std(values):
    values = np.array(values, dtype=float)
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    return values.mean(), std


def find_history(model, dirs):
    for d in dirs:
        path = os.path.join(d, f"history_{model}.csv")
        if os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries", nargs="+", default=["results/test_summary_final.csv"])
    parser.add_argument("--history-dirs", nargs="+", default=["results"])
    parser.add_argument("--out", default="results/final_table.csv")
    args = parser.parse_args()

    groups = defaultdict(list)
    for summary in args.summaries:
        with open(summary) as f:
            for row in csv.DictReader(f):
                config = re.sub(r"_seed\d+$", "", row["model"])
                groups[config].append(row)

    table = []
    for config in sorted(groups):
        runs = groups[config]
        out = {"config": config, "seeds": len(runs)}

        for col in TEST_COLS:
            m, s = mean_std([r[col] for r in runs])
            out[f"test_{col}_mean"] = m
            out[f"test_{col}_std"] = s

        best_val, ips, seconds, gpu_hours = [], [], [], []
        for r in runs:
            path = find_history(r["model"], args.history_dirs)
            if path is None:
                print(f"Missing history file for {r['model']}", flush=True)
                continue
            with open(path) as f:
                hist = list(csv.DictReader(f))
            best_val.append(max(float(h["val_auroc"]) for h in hist))
            ips.append(np.mean([float(h["images_per_sec"]) for h in hist]))
            seconds.append(sum(float(h["train_seconds"]) for h in hist))
            gpu_hours.append(sum(float(h["gpu_hours"]) for h in hist))

        out["best_val_auroc_mean"], out["best_val_auroc_std"] = mean_std(best_val) if best_val else (float("nan"), float("nan"))
        out["images_per_sec_mean"], out["images_per_sec_std"] = mean_std(ips) if ips else (float("nan"), float("nan"))
        out["train_seconds_mean"], out["train_seconds_std"] = mean_std(seconds) if seconds else (float("nan"), float("nan"))
        out["train_gpu_hours_total"] = sum(gpu_hours)
        table.append(out)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)

    print(f"{'config':<28}{'seeds':>6}{'test AUROC':>18}{'rare AUROC':>18}{'F1':>18}{'rare F1':>18}{'img/s':>10}{'train s':>10}")
    for t in table:
        print(
            f"{t['config']:<28}{t['seeds']:>6}"
            f"{t['test_mean_auroc_mean']:>10.4f} ± {t['test_mean_auroc_std']:.4f}"
            f"{t['test_rare_auroc_mean']:>10.4f} ± {t['test_rare_auroc_std']:.4f}"
            f"{t['test_mean_f1_mean']:>10.4f} ± {t['test_mean_f1_std']:.4f}"
            f"{t['test_rare_f1_mean']:>10.4f} ± {t['test_rare_f1_std']:.4f}"
            f"{t['images_per_sec_mean']:>10.0f}{t['train_seconds_mean']:>10.0f}"
        )


if __name__ == "__main__":
    main()
