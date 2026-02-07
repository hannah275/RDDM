import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.signal import resample_poly
import matplotlib.pyplot as plt
import neurokit2 as nk
import neurokit2.ppg as ppg_func
from biosppy.signals import ecg as ecg_func

target_frequency = 128

def getRPeaks(ecg):
    ecg = nk.ecg_clean(ecg, sampling_rate=128, method="pantompkins1985")
    rpeaks, = ecg_func.hamilton_segmenter(signal=ecg, sampling_rate=128)
    rpeaks, = ecg_func.correct_rpeaks(signal=ecg, rpeaks=rpeaks, sampling_rate=128, tol=0.05)
    _, rpeaks = ecg_func.extract_heartbeats(signal=ecg, rpeaks=rpeaks, sampling_rate=128, before=0.2, after=0.4)
    print("ECG", rpeaks)
    return rpeaks

def getPPGPeaks(ppg):
    ppg = nk.ppg_clean(ppg, sampling_rate=128)
    ppg_peaks = ppg_func.ppg_findpeaks(-ppg, 128)['PPG_Peaks']
    print("PPG", ppg_peaks)
    return ppg_peaks
    
def getPTT(rpeaks, ppg_peaks):
    ptt = []
    count = 0
    for i in range(len(rpeaks)):
        found = False
        if i + 1 == len(rpeaks):
            while count < len(ppg_peaks) and not found:
                if ppg_peaks[count] > rpeaks[i]:# and ppg_peaks[count] < rpeaks[i + 1]:
                    ptt.append(ppg_peaks[count] - rpeaks[i])
                    found = True
                    count += 1
        else:
            while  count < len(ppg_peaks) and not found and ppg_peaks[count] < rpeaks[i + 1]:
                if ppg_peaks[count] > rpeaks[i]:# and ppg_peaks[count] < rpeaks[i + 1]:
                    ptt.append(ppg_peaks[count] - rpeaks[i])
                    found = True
                count += 1
    print("Ptt ", ptt)
    print("Mean", np.mean(np.array(ptt)))
    return ptt

def displayDALIA():
    for i in range(1, 16):
        print(f"I {i}")
        m = pd.read_pickle(f'../databases/DALIA/S{i}/S{i}.pkl')
        
        ecg = resample_poly(m['signal']['chest']['ECG'], target_frequency, 700)
        ecg = np.reshape(ecg, (-1))[0:128*4]
        rpeaks = getRPeaks(ecg)
        plt.vlines(rpeaks, -5, 5, color="purple", label="ecg peaks")
        
        ppg = resample_poly(m['signal']['wrist']['BVP'], target_frequency, 64)
        ppg = np.reshape(ppg, (-1))[0:128*4]
        ppg_peaks = getPPGPeaks(ppg)
        plt.vlines(ppg_peaks, -5, 5, color="green", label="ppg peaks")
        
        x = np.arange(0, ecg.shape[0], 1)
        plt.plot(x, ecg, label="ecg")
        plt.plot(x, ppg*0.05, label="ppg")
        plt.legend()
        plt.show()
        
        ptt = getPTT(rpeaks, ppg_peaks)
        #zeros = np.zeros(round(np.mean(np.array(ptt))))
        #ecg = np.hstack([zeros, ecg])[0:512]
        ptt = round(np.mean(np.array(ptt)))
        ppg = ppg[ptt:len(ppg)]
        ecg = ecg[0:len(ecg)-ptt]
        x = np.arange(0, ecg.shape[0], 1)
        
        rpeaks = getRPeaks(ecg)
        plt.vlines(rpeaks, -5, 5, color="purple", label="ecg peaks")
        ppg_peaks = getPPGPeaks(ppg)
        plt.vlines(ppg_peaks, -5, 5, color="green", label="ppg peaks")
        
        plt.plot(x, ecg, label="ecg")
        plt.plot(x, ppg*0.05, label="ppg")
        plt.legend()
        plt.show()


displayDALIA()