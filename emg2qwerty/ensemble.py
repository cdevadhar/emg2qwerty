from emg2qwerty.lightning import TDSLstmCTCModule

import torch

paths = ["E:/emg2qwerty/logs/2026-11-27/00-52-01/checkpoints/epoch=0-step=120.ckpt", "E:/emg2qwerty/logs/2026-11-27/00-56-17/checkpoints/epoch=0-step=120.ckpt","E:/emg2qwerty/logs/2026-11-27/01-03-53/checkpoints/epoch=93-step=11280.ckpt"]


for path in paths:
    checkpoint = torch.load(path, map_location="cpu")
    print(checkpoint)
    print()




