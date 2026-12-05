
from tbparse import SummaryReader
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os

LOG_ROOT = "./logs"
OUTPUT_DIR = "./plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

event_files = glob.glob(
    os.path.join(LOG_ROOT, "**", "events.out.tfevents.*"),
    recursive=True
)

runs = {}

for f in event_files:
    relative = os.path.relpath(f, LOG_ROOT)
    parts = relative.split(os.sep)

    experiment = parts[0]
    version = parts[-2]

    key = (experiment, version)
    runs.setdefault(key, []).append(f)

data = {}

for (experiment, version), files in runs.items():
    dfs = [SummaryReader(f).scalars for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values("step")

    data[f"{experiment}/{version}"] = df

print(f"Loaded {len(data)} runs")

metrics = [
    "train/loss",
    "val/loss",
    "train/CER",
    "val/CER",
]

for tag in metrics:
    plt.figure(figsize=(12, 6))

    plotted = False

    for run_name, df in data.items():
        metric = df[df["tag"] == tag].copy()

        if metric.empty:
            continue

        # Cut off initial training loss
        if tag == "train/loss":
            metric = metric[metric["step"] >= 100]

        if tag == "val/loss":
            metric = metric[metric["step"] >= 150]

        if "CER" in tag:
            metric.loc[metric["value"] > 100, "value"] = 100

        if metric.empty:
            continue

        plt.plot(
            metric["step"],
            metric["value"],
            label=run_name
        )

        plotted = True

    if plotted:
        plt.xlabel("Step")
        plt.ylabel(tag)
        plt.title(f"{tag} Comparison")
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{tag.replace('/', '_')}.png"))

    plt.close()

print(f"Plots saved to {OUTPUT_DIR}/")