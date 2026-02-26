import numpy as np
import streamlit as st
import matplotlib as plt
import pandas as pd
import subprocess
import time

def visualise():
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
        ppg_signal = ppg_signal["ppg"]
        ppg_signal.to_csv("./ppg_signal.csv")
        ppg_signal_displayed.line_chart(ppg_signal, x_label = "Time", y_label = "Magnitude")
        subprocess.run(["cd", "~/Documents/CS310/PPGTOECG/RDDM"])
        subprocess.run(["python", "get_generated_ecg.py"])
        generated_ecg = pd.read_csv("./ecg_signal.csv")
        ecg_signal_displayed.line_chart(generated_ecg, x_label="Time", y_label = "Magnitude")
    
visualise()

