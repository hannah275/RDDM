
import scipy.io as sio
import struct 
from scipy.signal import resample_poly
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
import neurokit2 as nk
import neurokit2.ppg as ppg_func
from biosppy.signals import ecg as ecg_func
import pdb
import itertools

target_frequency = 128
window_size = 2
random_seed = 42

def getRPeaks(ecg):
    ecg = nk.ecg_clean(ecg, sampling_rate=128, method="pantompkins1985")
    rpeaks, = ecg_func.hamilton_segmenter(signal=ecg, sampling_rate=128)
    rpeaks, = ecg_func.correct_rpeaks(signal=ecg, rpeaks=rpeaks, sampling_rate=128, tol=0.05)
    _, rpeaks = ecg_func.extract_heartbeats(signal=ecg, rpeaks=rpeaks, sampling_rate=128, before=0.2, after=0.4)
    return rpeaks

def getPPGPeaks(ppg):
    ppg = nk.ppg_clean(ppg, sampling_rate=128)
    #by does -ppg, the ppg signal is inversed so the valleys become peaks
    ppg_peaks = ppg_func.ppg_findpeaks(-ppg, 128)['PPG_Peaks']
    return ppg_peaks
    
#takes the ecg and ppg and returns the average pulse transit time   
def getPTT(ecg, ppg):
    rpeaks = getRPeaks(ecg)
    ppg_peaks = getPPGPeaks(ppg)
    ptt = []
    count = 0
    for i in range(len(rpeaks)):
        found = False
        if i + 1 == len(rpeaks): #prevents an out of bounds error
            while count < len(ppg_peaks) and not found:
                #if ppg peak is after a ecg peak
                if ppg_peaks[count] > rpeaks[i]:# and ppg_peaks[count] < rpeaks[i + 1]:
                    #add the time between those two peaks
                    ptt.append(ppg_peaks[count] - rpeaks[i])
                    found = True
                count += 1
        else:
            while  count < len(ppg_peaks) and not found and ppg_peaks[count] < rpeaks[i + 1]:
                #pdb.set_trace()
                if ppg_peaks[count] > rpeaks[i]:# and ppg_peaks[count] < rpeaks[i + 1]:
                    ptt.append(ppg_peaks[count] - rpeaks[i])
                    found = True
                count += 1
    return round(np.mean(np.array(ptt)))

#def flatten2DList(x)

def getDALIA():
    #QUESTION - DOES THIS BREAK THE FUNDAMENTAL RULE OF MACHINE LEARNING?
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/DALIA/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/DALIA/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/DALIA/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/DALIA/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    ptts = []
    for i in range(1, 16):
        WHERE_DATA_IS_STORED = f"../databases/DALIA/S{i}/S{i}.pkl"
        m = pd.read_pickle(WHERE_DATA_IS_STORED)
        ecg_frequency = 700
        ecg = resample_poly(m['signal']['chest']['ECG'], target_frequency, ecg_frequency)
        ecg = np.reshape(ecg, (-1))
        ppg = resample_poly(m['signal']['wrist']['BVP'], target_frequency, 64)
        ppg = np.reshape(ppg, (-1))
        #ecg_everyone.append(ecg)
        #ppg_everyone.append(ppg)
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        #ecg_splits = ecg_splits.numpy()
        ecg_everyone.append(ecg_splits)  
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        #ppg_splits = ppg_splits.numpy()
        ppg_everyone.append(ppg_splits)
    print("DALIA MEAN")
    print(np.mean(np.array(ptts)))
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)

#getDALIA()

def getWESAD():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/WESAD/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/WESAD/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/WESAD/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/WESAD/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    ptts = []
    for i in range(2, 18):
        if i != 12:
            WHERE_DATA_IS_STORED = f"../databases/WESAD/S{i}/S{i}.pkl"
            m = pd.read_pickle(WHERE_DATA_IS_STORED)
            ecg_frequency = 700
            ecg = resample_poly(m['signal']['chest']['ECG'], target_frequency, ecg_frequency)
            ecg = np.reshape(ecg, (-1))
            ppg = resample_poly(m['signal']['wrist']['BVP'], target_frequency, 64)
            ppg = np.reshape(ppg, (-1))
            ptt = getPTT(ecg, ppg)
            ptts.append(ptt)
            ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
            ecg = ecg[0:len(ecg)-(128*4)]    
            ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
            ppg_everyone.append(ppg_splits)  
            ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
            ecg_everyone.append(ecg_splits)  
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)
    

#getWESAD()

def getBIDMC():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/BIDMC/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/BIDMC/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/BIDMC/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/BIDMC/ppg_test_{window_size}sec.npy"
    
    WHERE_DATA_IS_STORED = "../databases/BIDMC/bidmc_data.mat"
    m = sio.loadmat(WHERE_DATA_IS_STORED, squeeze_me = True, struct_as_record = False)
    ecg_everyone = []
    ppg_everyone = []
    ptts = []
    for j in m['data']:
        ecg = resample_poly(getattr(getattr(j, 'ekg'), 'v'), target_frequency, getattr(getattr(j, 'ekg'), 'fs'))
        ppg = resample_poly(getattr(getattr(j, 'ppg'), 'v'), target_frequency, getattr(getattr(j, 'ppg'), 'fs'))
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)  
    print("BIDMC MEAN")
    print(np.mean(np.array(ptts)))
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)
    
#getBIDMC()

def getCAPNO():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/CAPNO/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/CAPNO/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/CAPNO/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/CAPNO/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    ptts = []
    
    for i in ["0009", "0015", "0016", "0018", "0023", "0028", "0029", "0030", "0031",
    "0032", "0035", "0038", "0103", "0104", "0105", "0115", "0121", "0122", "0123",
    "0125", "0127", "0128", "0133", "0134", "0142", "0147", "0148", "0149", "0150",
    "0309", "0311", "0312", "0313", "0322", "0325", "0328", "0329", "0330", "0331",
    "0332", "0333", "0370"]:
        WHERE_DATA_IS_STORED = f"../databases/CAPNO/{i}_8min_signal.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg_frequency = 700
        ecg = resample_poly(m['ecg_y'], target_frequency, pd.read_csv(f"../databases/CAPNO/param/{i}_8min_param.csv")["samplingrate_ecg"].values[0])
        ecg = np.reshape(ecg, (-1))
        ppg = resample_poly(m['pleth_y'], target_frequency, pd.read_csv(f"../databases/CAPNO/param/{i}_8min_param.csv")["samplingrate_pleth"].values[0])
        ppg = np.reshape(ppg, (-1))
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)
    print("CAPNO")
    print(np.mean(np.array(ptts)))
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)

#getCAPNO()

def getMIMIC():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/MIMIC/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/MIMIC/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/MIMIC/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/MIMIC/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    ptts = []
    for i in range(1, 20):
        WHERE_DATA_IS_STORED = f"../databases/MIMIC/mimic_perform_af_{i:03}_data.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg = resample_poly(m['ECG'], target_frequency, 125)
        ecg = np.reshape(ecg, (-1))
        ppg = resample_poly(m['PPG'], target_frequency, 125)
        ppg = np.reshape(ppg, (-1))
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)
    
    for i in range(1, 17):
        WHERE_DATA_IS_STORED = f"../databases/MIMIC/mimic_perform_non_af_{i:03}_data.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg = resample_poly(m['ECG'], target_frequency, 125)
        ecg = np.reshape(ecg, (-1))
        ppg = resample_poly(m['PPG'], target_frequency, 125)
        ppg = np.reshape(ppg, (-1))
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)
    print("MIMIC mean")
    print(np.mean(np.array(ptts)))
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)

getMIMIC()

def getMIMICTest():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/MIMIC/ecg_non_af_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/MIMIC/ppg_non_af_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/MIMIC/ecg_af_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/MIMIC/ppg_af_{window_size}sec.npy"
    ecg_test = []
    ppg_test = []
    ppg_train = []
    ecg_train = []
    ptts = []
    for i in [14, 16]:
        WHERE_DATA_IS_STORED = f"../databases/MIMIC/mimic_perform_af_{i:03}_data.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg = resample_poly(m['ECG'], target_frequency, 125)
        ecg = np.reshape(ecg, (-1))
        ppg = resample_poly(m['PPG'], target_frequency, 125)
        ppg = np.reshape(ppg, (-1))
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_test.append(ecg_splits)  
        
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_test.append(ppg_splits)
    
    for i in [8, 6, 3, 11, 1]:
        WHERE_DATA_IS_STORED = f"../databases/MIMIC/mimic_perform_non_af_{i:03}_data.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg = resample_poly(m['ECG'], target_frequency, 125)
        ecg = np.reshape(ecg, (-1))
        ppg = resample_poly(m['PPG'], target_frequency, 125)
        ppg = np.reshape(ppg, (-1))
        ptt = getPTT(ecg, ppg)
        ptts.append(ptt)
        ppg = ppg[ptt:len(ppg)-(128*4) + ptt]
        ecg = ecg[0:len(ecg)-(128*4)]
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_train.append(ecg_splits)  
        
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_train.append(ppg_splits)
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)

#getMIMICTest()
