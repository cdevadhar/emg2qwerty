from emg2qwerty.lightning import TDSLstmCTCModule
from emg2qwerty import data
from emg2qwerty import transforms
from emg2qwerty import metrics

import numpy as np
import torch

paths = ["E:/emg2qwerty/logs/2026-11-27/01-03-53/checkpoints/epoch=93-step=11280.ckpt", "E:/emg2qwerty/logs/2026-11-30/01-02-28/checkpoints/epoch=78-step=9480.ckpt", "E:/emg2qwerty/logs/2026-11-30/11-51-48/checkpoints/epoch=106-step=12840.ckpt"]
test_data = data.WindowedEMGDataset("E:/emg2qwerty/data/2021-06-02-1622682789-keystrokes-dca-study@1-0efbe614-9ae6-4131-9192-4398359b4f5f.hdf5", transform=transforms.Compose([transforms.ToTensor(("emg_left", "emg_right"), 1), transforms.LogSpectrogram(64, 16)]))
inputs = test_data[0][0].unsqueeze(1)
labels = test_data[0][1]
inputs = inputs.to("cuda")
logs = []
models = []
for path in paths:
    model = TDSLstmCTCModule.load_from_checkpoint(path)
    models.append(model)
    model.eval()
    model.to("cuda")
    
    with torch.no_grad():
        logs.append(model(inputs))


outputs = []
for l in logs:
    outputs.append(torch.exp(l))


T, N, C = outputs[0].shape
stacked = torch.zeros((len(outputs), T, N, C), device="cuda")

for i in range(len(outputs)):
    stacked[i] = outputs[i]

avg_out = torch.log(torch.mean(stacked, dim=0))

predictions = models[0].decoder.decode_batch(emissions=avg_out.detach().cpu().numpy(), emission_lengths=np.array([len(avg_out)]))
target = data.LabelData.from_labels(labels)
cer_class = metrics.CharacterErrorRates()
cer_class.update(predictions[0], target)

print(cer_class.compute())






















