from tbparse import SummaryReader
import matplotlib.pyplot as plt

log_dir = "./logs/cnn_baseline_40ep/lightning_logs/version_0/events.out.tfevents.1795572585.instance-20261125-003600"
# ./logs/convonly_bilstm320_80ep/lightning_logs/version_0/events.out.tfevents.1796010149.VIK-DESKTOP
# ./logs/convonly_bilstm320_80ep/lightning_logs/version_0/events.out.tfevents.1796013376.VIK-DESKTOP
# ./logs/convonly_bilstm320_80ep/lightning_logs/version_0/events.out.tfevents.1796013381.VIK-DESKTOP

reader = SummaryReader(log_dir)

df = reader.scalars

print(df.head(30))

train_loss = df[df["tag"] == "train/loss"]
train_loss = train_loss[train_loss["step"] >= 150]

val_loss = df[df["tag"] == "val/loss"]
val_loss = val_loss[val_loss["step"] >= 150]

steps = train_loss["step"]
values = train_loss["value"]

val_steps = val_loss["step"]
val_values = val_loss["value"]

print(train_loss)

plt.plot(steps, values, label="Training Loss")
plt.plot(val_steps, val_values, label="Validation Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Baseline Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.show()


train_CER = df[df["tag"] == "train/CER"]
train_CER[train_CER["value"] > 100] = 100

val_CER = df[df["tag"] == "val/CER"]
val_CER[val_CER["value"] > 100] = 100

cer_steps = train_CER["step"]
cer_values = train_CER["value"]

cer_val_steps = val_CER["step"]
cer_val_values = val_CER["value"]

plt.plot(cer_steps, cer_values, label="Training CER")
plt.plot(cer_val_steps, cer_val_values, label="Validation CER")
plt.xlabel("Step")
plt.ylabel("CER (%)")
plt.title("Baseline Training and Validation Character Error Rate")
plt.legend()
plt.grid(True)
plt.show()

# plt.plot(df["step"], df["train/loss"], label="Train")
# plt.plot(df["step"], df["val/loss"], label="Validation")
# plt.legend()
# plt.show()