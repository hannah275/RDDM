import scipy.io as sio
import struct 
from scipy.signal import resample_poly
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split

target_frequency = 128
window_size = 8
random_seed = 42

def getBIDMC():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/BIDMC/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/BIDMC/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/BIDMC/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/BIDMC/ppg_test_{window_size}sec.npy"
    
    WHERE_DATA_IS_STORED = "../databases/BIDMC/bidmc_data.mat"
    m = sio.loadmat(WHERE_DATA_IS_STORED, squeeze_me = True, struct_as_record = False)
    ecg_everyone = []
    ppg_everyone = []
    for j in m['data']:
        #ensure that all ecgs are of the same frequency
            
        ecg = resample_poly(getattr(getattr(j, 'ekg'), 'v'), target_frequency, getattr(getattr(j, 'ekg'), 'fs'))
        #https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        
        #https://stackoverflow.com/questions/34097281/convert-a-tensor-to-numpy-array-in-tensorflow
        ecg_everyone.append(ecg_splits)  
        #ensure that all ppgs are of the same frequency 
        ppg = resample_poly(getattr(getattr(j, 'ppg'), 'v'), target_frequency, getattr(getattr(j, 'ppg'), 'fs'))
        #https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        #https://stackoverflow.com/questions/34097281/convert-a-tensor-to-numpy-array-in-tensorflow
        ppg_everyone.append(ppg_splits)  
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    
    #Ensure it is in the correct format
    '''ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    '''
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)
    
getBIDMC()

def getWESAD():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/WESAD/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/WESAD/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/WESAD/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/WESAD/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    for i in range(2, 18):
        if i != 12:
            WHERE_DATA_IS_STORED = f"../databases/WESAD/S{i}/S{i}.pkl"
            m = pd.read_pickle(WHERE_DATA_IS_STORED)
            ecg_frequency = 700
            #ensure that all ecgs are of the same frequency
            ecg = resample_poly(m['signal']['chest']['ECG'], target_frequency, ecg_frequency)
            ecg = np.reshape(ecg, (-1))
            #splits it up into segments of size window_size
            ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
            #ecg_splits = ecg_splits.numpy().flatten()
            ecg_everyone.append(ecg_splits)  
            
            #ensure that all ppgs are of the same frequency
            ppg = resample_poly(m['signal']['wrist']['BVP'], target_frequency, 64)
            ppg = np.reshape(ppg, (-1))
            #splits it up into segments of size window_size
            ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
            #ppg_splits = ppg_splits.numpy().flatten()
            ppg_everyone.append(ppg_splits)  
    
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    
    #Ensure it is in the correct format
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
    

getWESAD()

def getDALIA():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/DALIA/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/DALIA/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/DALIA/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/DALIA/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    for i in range(1, 16):
        WHERE_DATA_IS_STORED = f"../databases/DALIA/S{i}/S{i}.pkl"
        m = pd.read_pickle(WHERE_DATA_IS_STORED)
        ecg_frequency = 700
        ecg = resample_poly(m['signal']['chest']['ECG'], target_frequency, ecg_frequency)
        ecg = np.reshape(ecg, (-1))
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        ppg = resample_poly(m['signal']['wrist']['BVP'], target_frequency, 64)
        ppg = np.reshape(ppg, (-1))
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)  
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    
    #Ensure it is in the correct format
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

getDALIA()

def getCAPNO():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/CAPNO/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/CAPNO/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/CAPNO/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/CAPNO/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    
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
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        ppg = resample_poly(m['pleth_y'], target_frequency, pd.read_csv(f"../databases/CAPNO/param/{i}_8min_param.csv")["samplingrate_pleth"].values[0])
        ppg = np.reshape(ppg, (-1))
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)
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

getCAPNO()


def getMIMIC():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/MIMIC/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/MIMIC/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/MIMIC/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/MIMIC/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    
    for i in range(1, 20):
        WHERE_DATA_IS_STORED = f"../databases/MIMIC/mimic_perform_af_{i:03}_data.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg = resample_poly(m['ECG'], target_frequency, 125)
        ecg = np.reshape(ecg, (-1))
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        ppg = resample_poly(m['PPG'], target_frequency, 125)
        ppg = np.reshape(ppg, (-1))
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)
    for i in range(1, 17):
        WHERE_DATA_IS_STORED = f"../databases/MIMIC/mimic_perform_non_af_{i:03}_data.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        ecg = resample_poly(m['ECG'], target_frequency, 125)
        ecg = np.reshape(ecg, (-1))
        ecg_splits = tf.signal.frame(ecg, 128*window_size, 128*1)
        ecg_everyone.append(ecg_splits)  
        ppg = resample_poly(m['PPG'], target_frequency, 125)
        ppg = np.reshape(ppg, (-1))
        ppg_splits = tf.signal.frame(ppg, 128*window_size, 128*1)
        ppg_everyone.append(ppg_splits)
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

def factsAboutDALIA():
    for i in range(1, 16):
        a = pd.read_csv(f'../databases/DALIA/S{i}/S{i}_quest.csv')
        #print(a.columns)
        print(a)

#factsAboutDALIA()

def factsAboutCAPNO():
    count = 1
    gender = []
    for i in ["0009", "0015", "0016", "0018", "0023", "0028", "0029", "0030", "0031",
    "0032", "0035", "0038", "0103", "0104", "0105", "0115", "0121", "0122", "0123",
    "0125", "0127", "0128", "0133", "0134", "0142", "0147", "0148", "0149", "0150",
    "0309", "0311", "0312", "0313", "0322", "0325", "0328", "0329", "0330", "0331",
    "0332", "0333", "0370"]:
        print(count)
        count += 1
        WHERE_DATA_IS_STORED = f"../databases/CAPNO/data/csv/{i}_8min_meta.csv"
        m = pd.read_csv(WHERE_DATA_IS_STORED)
        gender.append(m['subject_age'][0])
        #print(m.keys())
        #print(m['pleth_y'])
        print(m)
    print(gender)
    gender = np.array(gender)
    print(gender)
    print(np.nanmax(gender))
    print(np.nanmin(gender))
    print(np.nanmean(gender))
#factsAboutCAPNO()

def factsAboutBIDMC():
    WHERE_DATA_IS_STORED = "../databases/BIDMC/bidmc_csv/bidmc_data.mat"
    ages = []
    for i in range(1, 54):
        f = open(f'../databases/BIDMC/bidmc_csv/bidmc_{i:02}_Fix.txt', 'r')
        f = f.readlines()#f.read()#f.readlines()
        print(f[5][4:])
        print(f)
        try:
            ages.append(int(f[5][4:].replace("\n", "")))
        except:
            print("Whoopy")
    ages = np.array(ages)
    print(ages)
    print("Mean ", np.mean(ages))
    print("Min ", np.min(ages))
    print("Max ", np.max(ages))
    '''
    WHERE_DATA_IS_STORED = "../databases/BIDMC/bidmc_csv/bidmc_data.mat"
    ages = []
    for i in range(1, 54):
        f = open(f'../databases/BIDMC/bidmc_csv/bidmc_{i:02}_Fix.txt', 'r')
        f = f.readlines()#f.read()#f.readlines()
        print(f[6][8:])
        #print(f)
        try:
            ages.append(f[6][8:].replace("\n", ""))
        except:
            print("Whoopy")
    ages = np.array(ages)
    female = 0
    male = 0
    for i in ages:
        if i == "M":
            male += 1
        elif i == "F":
            female += 1
    print("Male ", male)
    print("Female ", female)
    print(ages)
    '''
#factsAboutBIDMC()

def factsAboutWESAD():
    ages = []
    for i in range(1, 18):
        if i != 1 and i != 12:
            f = open(f'../databases/WESAD/S{i}/S{i}_readme.txt', 'r')
            f = f.readlines()#f.read()#f.readlines()
            print("*"*100)
            print(f[1])
            print(f[1][5:])
            print(f)
            try:
                ages.append(int(f[1][5:].replace("\n", "")))
            except:
                print("Whoopy")
    ages = np.array(ages)
    print(ages)
    print("Mean ", np.mean(ages))
    print("Min ", np.min(ages))
    print("Max ", np.max(ages))
    '''
    for i in range(1, 18):
        if i != 1 and i != 12:
            f = open(f'../databases/WESAD/S{i}/S{i}_readme.txt', 'r')
            f = f.readlines()#f.read()#f.readlines()
            print("*"*100)
            print(f[4])
            print(f[4][8:])
            print(f)
            try:
                ages.append(f[4][8:].replace("\n", ""))
            except:
                print("Whoopy")
    ages = np.array(ages)
    female = 0
    male = 0
    for i in ages:
        if i == "male":
            male += 1
        elif i == "female":
            female += 1
    print("Male ", male)
    print("Female ", female)
    print(ages)
    '''
#factsAboutWESAD()