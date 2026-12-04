import pandas as pd

hrs = pd.read_csv("results/gpu_hours_runs.csv")
rows = []
for _, r in hrs.iterrows():
    d = pd.read_csv(f"logs/gpu_util_{int(r.job_id)}.csv", skipinitialspace=True)
    d.columns = ["timestamp", "index", "util", "memory"]
    d["util"] = d["util"].str.replace("%", "").str.strip().astype(float)
    d = d[(d["index"] < r.gpus) & (d["util"] > 0)]
    rows.append({"job_id": int(r.job_id), "gpus": r.gpus, "sampler": r.sampler, "seed": r.seed, "avg_active_util": round(d["util"].mean(), 1)})
out = pd.DataFrame(rows)
out.to_csv("results/gpu_util_runs.csv", index=False)
print(out.groupby(["gpus", "sampler"])["avg_active_util"].mean().round(1))
print(out.groupby("gpus")["avg_active_util"].mean().round(1))
print("overall", round(out["avg_active_util"].mean(), 1))
