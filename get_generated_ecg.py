from diffusion import load_pretrained_DPM_with_cpu
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings("ignore")
import random
import numpy as np
import pandas as pd

def set_deterministic(seed):
    # seed by default is None 
    if seed is not None:
        print(f"Deterministic with seed = {seed}")
        random.seed(seed) 
        np.random.seed(seed) 
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True 
        torch.backends.cudnn.benchmark = False 
        warnings.warn('You have chosen to seed training. '
              'This will turn on the CUDNN deterministic setting, '
              'which can slow down your training considerably! '
              'You may see unexpected behavior when restarting '
              'from checkpoints.')

set_deterministic(31)

PATH = "./checkpoints/"
nT = 10
device = "cpu" # "cuda"
dpm, Conditioning_network1, Conditioning_network2 = load_pretrained_DPM_with_cpu(
    PATH=PATH,
    nT=nT,
    type="RDDM",
    device=device #"cuda"
)

dpm = nn.DataParallel(dpm)
Conditioning_network1 = nn.DataParallel(Conditioning_network1)
Conditioning_network2 = nn.DataParallel(Conditioning_network2)

dpm.eval()
Conditioning_network1.eval()
Conditioning_network2.eval()


ppg_signal = pd.read_csv("./ppg_signal.csv")
ppg_signal = ppg_signal.to_numpy()
print(ppg_signal)
ppg_signal = ppg_signal[:, 1]
ppg_signal = ppg_signal.reshape([1, 1, -1])
print(ppg_signal)
ppg_signal = torch.from_numpy(ppg_signal)

ppg_signal = ppg_signal.float().to(device)
generated_ecg = []

window_size = 2

for ppg_window in torch.split(ppg_signal, 128*4, dim=-1):
    if ppg_window.shape[-1] != 128*4:
        
        ppg_window = F.pad(ppg_window, (0, 128*4 - ppg_window.shape[-1]), "constant", 0)

    ppg_conditions1 = Conditioning_network1(ppg_window)
    ppg_conditions2 = Conditioning_network2(ppg_window)

    xh = dpm(
        cond1=ppg_conditions1, 
        cond2=ppg_conditions2, 
        mode="sample", 
        window_size=128*window_size
    )
    
    generated_ecg.append(xh.cpu().numpy().flatten())

'''
ppg_conditions1 = Conditioning_network1(ppg_signal)
ppg_conditions2 = Conditioning_network2(ppg_signal)

generated_ecg = dpm(
    cond1=ppg_conditions1, 
    cond2=ppg_conditions2, 
    mode="sample", 
    window_size=128*window_size
)

generated_ecg = generated_ecg.cpu().numpy()
'''
generated_ecg = np.array(generated_ecg)
generated_ecg = generated_ecg.reshape(-1, 1)
#generated_ecg = np.concatenate("ecg", generated_ecg)
#generated_ecg = pd.DataFrame(generated_ecg)
#print(generated_ecg.shape)
#generated_ecg.to_csv("./ecg_signal.csv")
np.savetxt("./ecg_signal.csv", generated_ecg, header = "ecg", delimiter="\n", comments = "")