import scipy.io as sio
import struct 
from scipy.signal import resample_poly
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
import pdb

target_frequency = 128
window_size = 2
random_seed = 42

def getDALIA():
    DATA_PATH_TO_STORE_ECG_TRAIN = f"../databases/DALIA/ecg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TRAIN = f"../databases/DALIA/ppg_train_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ACC_TRAIN_X = f"../databases/DALIA/acc_train_x_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ACC_TEST_X = f"../databases/DALIA/acc_test_x_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ACC_TRAIN_Y = f"../databases/DALIA/acc_train_y_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ACC_TEST_Y = f"../databases/DALIA/acc_test_y_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ACC_TRAIN_Z = f"../databases/DALIA/acc_train_z_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ACC_TEST_Z = f"../databases/DALIA/acc_test_z_{window_size}sec.npy"
    DATA_PATH_TO_STORE_ECG_TEST = f"../databases/DALIA/ecg_test_{window_size}sec.npy"
    DATA_PATH_TO_STORE_PPG_TEST = f"../databases/DALIA/ppg_test_{window_size}sec.npy"
    ecg_everyone = []
    ppg_everyone = []
    acc_everyone_x = []
    acc_everyone_y = []
    acc_everyone_z = []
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
        acc = resample_poly(m['signal']['wrist']['ACC'], target_frequency, 32)
        acc_x = acc[:,0]
        acc_y = acc[:,1]
        acc_z = acc[:,2]
        acc_x = np.reshape(acc_x, (-1))
        acc_y = np.reshape(acc_y, (-1))
        acc_z = np.reshape(acc_z, (-1))
        acc_splits_x = tf.signal.frame(acc_x, 128*window_size, 128*1)
        acc_splits_y = tf.signal.frame(acc_y, 128*window_size, 128*1)
        acc_splits_z = tf.signal.frame(acc_z, 128*window_size, 128*1)
        acc_everyone_x.append(acc_splits_x)
        acc_everyone_y.append(acc_splits_y)
        acc_everyone_z.append(acc_splits_z)    
    pdb.set_trace()
    ppg_train, ppg_test, ecg_train, ecg_test = train_test_split(ppg_everyone, ecg_everyone, test_size = 0.2, random_state=random_seed)
    acc_train_x, acc_test_x, acc_train_y, acc_test_y = train_test_split(acc_everyone_x, acc_everyone_y, test_size = 0.2, random_state=random_seed)
    acc_train_x, acc_test_x, acc_train_z, acc_test_z = train_test_split(acc_everyone_x, acc_everyone_z, test_size = 0.2, random_state=random_seed)
    pdb.set_trace()
    ppg_train = np.array([item for i in ppg_train for item in i])
    ppg_train = np.reshape(ppg_train, (-1, 128 * window_size))
    ppg_test = np.array([item for i in ppg_test for item in i])
    ppg_test = np.reshape(ppg_test, (-1, 128 * window_size))
    acc_train_x = np.array([item for i in acc_train_x for item in i])
    acc_train_x = np.reshape(acc_train_x, (-1, 128 * window_size))
    acc_test_x = np.array([item for i in acc_test_x for item in i])
    acc_test_x = np.reshape(acc_test_x, (-1, 128 * window_size))
    acc_train_y = np.array([item for i in acc_train_y for item in i])
    acc_train_y = np.reshape(acc_train_y, (-1, 128 * window_size))
    acc_test_y = np.array([item for i in acc_test_y for item in i])
    acc_test_y = np.reshape(acc_test_y, (-1, 128 * window_size))
    acc_train_z = np.array([item for i in acc_train_z for item in i])
    acc_train_z = np.reshape(acc_train_z, (-1, 128 * window_size))
    acc_test_z = np.array([item for i in acc_test_z for item in i])
    acc_test_z = np.reshape(acc_test_z, (-1, 128 * window_size))
    pdb.set_trace()
    ecg_train = np.array([item for i in ecg_train for item in i])
    ecg_train = np.reshape(ecg_train, (-1, 128 * window_size))
    ecg_test = np.array([item for i in ecg_test for item in i])
    ecg_test = np.reshape(ecg_test, (-1, 128 * window_size))
    print("PPG_TRAIN", ppg_train.shape)
    print("PPG_TEST", ppg_test.shape)
    print("ECG_TRAIN", ecg_train.shape)
    print("ECG_TEST", ecg_test.shape)
    np.save(DATA_PATH_TO_STORE_PPG_TRAIN, ppg_train)       
    np.save(DATA_PATH_TO_STORE_ECG_TRAIN, ecg_train)
    np.save(DATA_PATH_TO_STORE_ACC_TRAIN_X, acc_train_x)       
    np.save(DATA_PATH_TO_STORE_ACC_TEST_X, acc_test_x)
    np.save(DATA_PATH_TO_STORE_ACC_TRAIN_Y, acc_train_y)       
    np.save(DATA_PATH_TO_STORE_ACC_TEST_Y, acc_test_y)
    np.save(DATA_PATH_TO_STORE_ACC_TRAIN_Z, acc_train_z)       
    np.save(DATA_PATH_TO_STORE_ACC_TEST_Z, acc_test_z)
    np.save(DATA_PATH_TO_STORE_PPG_TEST, ppg_test)       
    np.save(DATA_PATH_TO_STORE_ECG_TEST, ecg_test)

getDALIA()


def factsAboutDALIA():
    for i in range(1, 16):
        a = pd.read_csv(f'../databases/DALIA/S{i}/S{i}_quest.csv')
        #print(a.columns)
        print(a)

#factsAboutDALIA()
