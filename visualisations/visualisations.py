import numpy as np
import streamlit as st
import matplotlib as plt
import pandas as pd
import subprocess
import time
import plotly.graph_objects as go
import neurokit2 as nk
import neurokit2.ppg as ppg_func
from biosppy.signals import ecg as ecg_func
from scipy.signal import resample_poly
from streamlit_plotly_events import plotly_events

def getRPeaks(ecg):
    ecg = nk.ecg_clean(ecg, sampling_rate=128, method="pantompkins1985")
    rpeaks, = ecg_func.hamilton_segmenter(signal=ecg, sampling_rate=128)
    rpeaks, = ecg_func.correct_rpeaks(signal=ecg, rpeaks=rpeaks, sampling_rate=128, tol=0.05)
    _, rpeaks = ecg_func.extract_heartbeats(signal=ecg, rpeaks=rpeaks, sampling_rate=128, before=0.2, after=0.4)
    return rpeaks

def getPPGPeaks(ppg):
    ppg = nk.ppg_clean(ppg, sampling_rate=128)
    ppg_peaks = ppg_func.ppg_findpeaks(ppg, 128)['PPG_Peaks']
    return ppg_peaks

#input is the time locations of peaks
#returns the heart rate in bpm
def calculateHeartRate(peaks):
    peaks = np.array(peaks)
    peaks = peaks.reshape(-1)
    firstpeaks = peaks[0:peaks.shape[0]-1]
    secondpeaks = peaks[1:peaks.shape[0]]
    diff = firstpeaks - secondpeaks
    diff = np.abs(diff)
    return int(60/(np.mean(diff)/128))

#inputs a container, data and a unique key
#It displays a graph of that data in the container
def createGraph(container, data, key):
    fig = go.Figure()
    data = np.array(data).reshape(-1)
    x = np.arange(0, len(data)/128, 1/128)
    fig.add_trace(go.Scatter(x =x, y = data))
    fig.update_layout(
        xaxis=dict(
            rangeslider=dict(
                visible=True
            ),
        )
    ) #this adds the slider
    fig = container.plotly_chart(fig, key = key)
    

    return fig, key + 1
    

def visualise():
    key = 1
    st.set_page_config(page_title="PPGTOECG")
    st.header("Converting PPG to ECG", text_alignment = "center")
    errormessage = st.empty()
    ppg_container, ecg_container = st.columns(2)
    ppg_container.write("PPG Signal")
    fig_ppg, key = createGraph(ppg_container, np.zeros(200), key)
    ecg_container.write("ECG Signal")
    fig_ecg, key = createGraph(ecg_container, np.zeros(200), key)
    uploaded_ppg_signal = st.file_uploader("Upload PPG Signal", type = ["csv", "pkl"], accept_multiple_files = False)
    
    #if user has uploaded a signal
    if uploaded_ppg_signal is not None:
        file_type = uploaded_ppg_signal.name.split(".")[1]
        #read signal
        ppg_frequency = st.number_input("Input ppg frequency in Hz", min_value = 1, value = 128, step = 1) 
        if file_type == "csv":
            ppg_signal = pd.read_csv(uploaded_ppg_signal)   
            ppg_title = st.selectbox("Where is the ppg signal stored", list(ppg_signal.columns))
        else:
            ppg_signal = pd.read_pickle(uploaded_ppg_signal) 
            ppg_title = st.text_input("Input where it is stored, seperate headers by a comma")
        if st.button("Generate ECG signal"):
            if file_type == "csv":
                ppg_signal = ppg_signal[ppg_title] #access the PPG signal
            else:
                for i in ppg_title.split(","):
                    try:
                        ppg_signal = ppg_signal[i.strip()] #accesses where PPG signal is header by header
                    except:
                        try:
                            errormessage.error(i + " cannot be found, options are " + str(list(ppg_signal.keys())))
                        except:
                            errormessage.error(i + " cannot be found, as there is no more headers to choose from")
                        st.stop()
                try:
                    errormessage.error("There are still more headers to chose from, options are " + str(list(ppg_signal.keys())))
                    st.stop()
                except:
                    ppg_signal = np.reshape(ppg_signal, -1)
                    ppg_signal = pd.Series(ppg_signal)
            ppg_signal = resample_poly(ppg_signal, 128, ppg_frequency)
            #the get_generated_ecg python file needs ppg_signal.csv file to run
            pd.Series(ppg_signal).to_csv("./ppg_signal.csv")
            
            #display signal as a graph
            fig_ppg.empty()
            fig_ppg, key = createGraph(ppg_container, ppg_signal, key)
            try:
                ppg_container.write("Heart rate is " + str(calculateHeartRate(getPPGPeaks(ppg_signal))) + " bpm")
                errormessage.write("Generating ECG signal now")
            except:
                #if the calculateheartrate function raises an error, ensures that the rest of the code can still run
                errormessage.write("Heart rate cannot be calculated, generating ECG signal")
           
            
            #generated ecg signal
            #subprocess.run(["cd", "~/Documents/CS310/PPGTOECG/RDDM"])
            subprocess.run(["python", "get_generated_ecg.py"])
            generated_ecg = pd.read_csv("./ecg_signal.csv")
            errormessage.empty()
            
            #display the generated ecg
            fig_ecg.empty()
            fig_ecg, key = createGraph(ecg_container, generated_ecg, key)
            ecg_container.write("Heart rate is " + str(calculateHeartRate(getRPeaks(generated_ecg))) + " bpm")
        
            csv_file_for_ecg = generated_ecg.to_csv().encode("utf-8")
            st.download_button("Download the generated ECG signal", csv_file_for_ecg, file_name="converted"+uploaded_ppg_signal.name.split(".")[0]+"intoECG.csv")
visualise()

