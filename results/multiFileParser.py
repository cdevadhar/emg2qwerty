
from tbparse import SummaryReader
import matplotlib.pyplot as plt
import pandas as pd
import glob
import os

LOG_ROOT = "./logs"
OUTPUT_DIR = "./plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# recurrent architectures comparison
event_files = [
            #    "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/cnn_baseline_40ep/lightning_logs/version_0/events.out.tfevents.1795572585.instance-20261125-003600",
            #    "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/lstm_1dir_512_40ep/lightning_logs/version_0/events.out.tfevents.1795739270.instance-20261125-003600",
            #    "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d01_40ep/lightning_logs/version_0/events.out.tfevents.1795746180.instance-20261125-003600",
            #    "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/vm_logs_monday_2/lightning_logs/version_0/events.out.tfevents.1796639915.instance-20261125-000352",
            #    "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/2026-11-27/08-56-26/lightning_logs/version_0/events.out.tfevents.1795769787.instance-20261125-000352",
               "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d01_80ep/lightning_logs/version_0/events.out.tfevents.1795755823.instance-20261125-003600",
               "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/conv_fc_bilstm192_80ep/lightning_logs/version_0/events.out.tfevents.1795982919.VIK-DESKTOP",
               "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/convonly_bilstm320_80ep/lightning_logs/version_0/events.out.tfevents.1796010149.VIK-DESKTOP"
               ]

# sampling rates/channel dropping comparison
# event_files = ["/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d03_80ep/lightning_logs/version_0/events.out.tfevents.1796029348.VIK-DESKTOP",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/2026-12-01/21-04-22/lightning_logs/version_0/events.out.tfevents.1796159064.instance-20261125-000352",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/2026-12-01/23-02-40/lightning_logs/version_0/events.out.tfevents.1796166162.instance-20261125-000352",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/2026-12-06/22-58-14/lightning_logs/version_0/events.out.tfevents.1796597895.instance-20261125-000352",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/2026-12-07/00-31-06/lightning_logs/version_0/events.out.tfevents.1796603467.instance-20261125-000352"]

# noise varying comparison
# event_files = ["/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d01_80ep/lightning_logs/version_0/events.out.tfevents.1795755823.instance-20261125-003600",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d03_80ep/lightning_logs/version_0/events.out.tfevents.1796029348.VIK-DESKTOP",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d03_noise5_80ep/lightning_logs/version_0/events.out.tfevents.1796155543.VIK-DESKTOP",
#                "/Users/chinmaydevadhar/Documents/GitHub/emg2qwerty/results/logs/bilstm_d03_noise10_80ep/lightning_logs/version_0/events.out.tfevents.1796158253.VIK-DESKTOP",
#                ]

runs = {}

for f in event_files:
    relative = os.path.relpath(f, LOG_ROOT)
    parts = relative.split(os.sep)

    experiment = parts[0]+"/"+parts[1]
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


# Print best (minimum) value for every metric in every run
print("\nBest metric values:")
for run_name, df in data.items():
    print(f"\n{run_name}")

    for tag in metrics:
        metric = df[df["tag"] == tag]

        if metric.empty:
            print(f"  {tag}: not logged")
            continue

        best = metric.loc[metric["value"].idxmin()]
        print(f"  {tag}: {best['value']:.4f} (step {int(best['step'])})")


# Individual metric plots
for tag in metrics:
    plt.figure(figsize=(12, 6))
    plotted = False

    for run_name, df in data.items():
        metric = df[df["tag"] == tag].copy()

        if metric.empty:
            continue

        if tag in ("train/loss", "val/loss"):
            metric = metric[metric["step"] >= 150]

        if "CER" in tag:
            metric.loc[metric["value"] > 100, "value"] = 100

        if metric.empty:
            continue

        plt.plot(metric["step"], metric["value"], label=run_name)
        plotted = True

    if plotted:
        plt.xlabel("Step")
        plt.ylabel(tag)
        plt.title(f"{tag} Comparison")
        plt.legend(["Bidirectional LSTM", "Conv + FC + Bidirectional LSTM", "Conv + Bidirectional LSTM"], fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{tag.replace('/', '_')}.png"))

    plt.close()


# Combined training and validation CER plot
plt.figure(figsize=(12, 6))

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

for i, (run_name, df) in enumerate(data.items()):
    color = colors[i % len(colors)]

    for tag, linestyle in [("train/CER", "--"), ("val/CER", "-")]:
        metric = df[df["tag"] == tag].copy()

        if metric.empty:
            continue

        metric.loc[metric["value"] > 100, "value"] = 100

        plt.plot(
            metric["step"],
            metric["value"],
            color=color,
            linestyle=linestyle,
            linewidth=2 if tag == "val/CER" else 1.5,
            alpha=0.85,
            label=f"{run_name} ({'Train' if tag == 'train/CER' else 'Val'})"
        )

plt.xlabel("Step")
plt.ylabel("CER (%)")
plt.title("Training and Validation CER Comparison")
plt.legend(["Bidirectional LSTM (Train CER)", "Bidirectional LSTM (Val CER)", "Conv + FC + Bidirectional LSTM (Train CER)", "Conv + FC + Bidirectional LSTM (Val CER)", "Conv + Bidirectional LSTM (Train CER)", "Conv + Bidirectional LSTM (Val CER)"], fontsize=8)
plt.grid(True, alpha=0.3)

# Explain line styles
plt.plot([], [], color="black", linestyle="-", label="Training")
plt.plot([], [], color="black", linestyle="--", label="Validation")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "combined_train_val_CER.png"))
plt.close()