import numpy as np
import matplotlib as plt
import pandas as pd
import streamlit as st
from diffusion import load_pretrained_DPM
import torch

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

def visualise():
    dpm, Conditioning_network1, Conditioning_network2 = load_pretrained_DPM(
        PATH=PATH,
        nT=nT,
        type="RDDM",
        device="cuda"
    )

    dpm = nn.DataParallel(dpm)
    Conditioning_network1 = nn.DataParallel(Conditioning_network1)
    Conditioning_network2 = nn.DataParallel(Conditioning_network2)

    dpm.eval()
    Conditioning_network1.eval()
    Conditioning_network2.eval()


    header = st.container(horizontal=True, horizontal_alignment="center")
    header.write("Converting PPG to ECG")
    ppg_container, ecg_container = st.columns(2)
    ppg_container.write("PPG Signal")
    data = np.empty(0)
    ppg_signal_displayed = ppg_container.line_chart(data, x_label = "Time", y_label = "Magnitude")
    ecg_container.write("ECG Signal")
    data = np.empty(0)
    ecg_signal_displayed = ecg_container.line_chart(data, x_label = "Time", y_label = "Magnitude")
    uploaded_ppg_signal = st.file_uploader("Upload PPG Signal", type = ["csv"], accept_multiple_files = False)
    if uploaded_ppg_signal is not None:
        ppg_signal = pd.read_csv(uploaded_ppg_signal)
        ppg_signal_displayed.line_chart(ppg_signal, x_label = "Time", y_label = "Magnitude")
        ppg_conditions1 = Conditioning_network1(ppg_signal)
        ppg_conditions2 = Conditioning_network2(ppg_signal)
        ppg_signal = torch.tensor(ppg_signal.values)
        generated_ecg = dpm(cond1 = ppg_conditions1, cond2 = ppg_conditions2, mode="sample", window_size = len(ppg_signal))
        ecg_signal_displayed.line_chart(generated_ecg, x_label="Time", y_label = "Magnitude")

visualise()
