import torch
import numpy as np
from tqdm import tqdm
import neurokit2 as nk
import sklearn.preprocessing as skp
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter
from scipy.signal import sosfilt

class ECGDataset(Dataset):
    #added to include accelerometer data too
    #the accelerometer data has 3 different directions
    def __init__(self, ecg_data, ppg_data, acc_x, acc_y, acc_z):
        self.ecg_data = ecg_data
        self.ppg_data = ppg_data
        self.acc_x_data = acc_x
        self.acc_y_data = acc_y
        self.acc_z_data = acc_z

    #preprocessing the accelerometer data
    def high_pass_filter(self, acc, N, Wn):
        #https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html
        sos = butter(N, Wn, 'hp', output='sos')
        filtered = sosfilt(sos, acc)
        return filtered
    
    def __getitem__(self, index):

        ecg = self.ecg_data[index]
        ppg = self.ppg_data[index]
        acc_x = self.acc_x_data[index]
        acc_y = self.acc_y_data[index]
        acc_z = self.acc_z_data[index]

        window_size = ecg.shape[-1]

        ppg = nk.ppg_clean(ppg.reshape(window_size), sampling_rate=128)
        ecg = nk.ecg_clean(ecg.reshape(window_size), sampling_rate=128, method="pantompkins1985")
        _, info = nk.ecg_peaks(ecg, sampling_rate=128, method="pantompkins1985", correct_artifacts=True, show=False)
        acc_x = self.high_pass_filter(acc_x, 6, 0.3)
        acc_y = self.high_pass_filter(acc_y, 6, 0.3)
        acc_z = self.high_pass_filter(acc_z, 6, 0.3)
        # Create a numpy array for ROI regions with the same shape as ECG
        ecg_roi_array = np.zeros_like(ecg.reshape(1, window_size))

        # Iterate through ECG R peaks and set values to 1 within the ROI regions
        roi_size = 32
        for peak in info["ECG_R_Peaks"]:
            roi_start = max(0, peak - roi_size // 2)
            roi_end = min(roi_start + roi_size, window_size)
            ecg_roi_array[0, roi_start:roi_end] = 1

        return ecg.reshape(1, window_size).copy(), ppg.reshape(1, window_size).copy(), acc_x.reshape(1, window_size).copy(), acc_y.reshape(1, window_size).copy(), acc_z.reshape(1, window_size).copy(), ecg_roi_array.copy() #, ppg_cwt.copy()

    def __len__(self):
        return len(self.ecg_data)

def get_datasets(
    DATA_PATH = "../databases/", 
    datasets=["DALIA"],
    window_size=2,
    ):

    ecg_train_list = []
    ppg_train_list = []
    acc_x_train_list = []
    acc_y_train_list = []
    acc_z_train_list = []
    ecg_test_list = []
    ppg_test_list = []
    acc_x_test_list = []
    acc_y_test_list = []
    acc_z_test_list = []
    
    for dataset in datasets:

        ecg_train = np.load(DATA_PATH + dataset + f"/ecg_train_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        ppg_train = np.load(DATA_PATH + dataset + f"/ppg_train_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        acc_x_train = np.load(DATA_PATH + dataset + f"/acc_train_x_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        acc_y_train = np.load(DATA_PATH + dataset + f"/acc_train_y_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        acc_z_train = np.load(DATA_PATH + dataset + f"/acc_train_z_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)

        ecg_test = np.load(DATA_PATH + dataset + f"/ecg_test_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        ppg_test = np.load(DATA_PATH + dataset + f"/ppg_test_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        acc_x_test = np.load(DATA_PATH + dataset + f"/acc_test_x_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        acc_y_test = np.load(DATA_PATH + dataset + f"/acc_test_y_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)
        acc_z_test = np.load(DATA_PATH + dataset + f"/acc_test_z_{window_size}sec.npy", allow_pickle=True).reshape(-1, 128*window_size)


        ecg_train_list.append(ecg_train)
        ppg_train_list.append(ppg_train)
        acc_x_train_list.append(acc_x_train)
        acc_y_train_list.append(acc_y_train)
        acc_z_train_list.append(acc_z_train)
        ecg_test_list.append(ecg_test)
        ppg_test_list.append(ppg_test)
        acc_x_test_list.append(acc_x_test)
        acc_y_test_list.append(acc_y_test)
        acc_z_test_list.append(acc_z_test)

    ecg_train = np.nan_to_num(np.concatenate(ecg_train_list).astype("float32"))
    ppg_train = np.nan_to_num(np.concatenate(ppg_train_list).astype("float32"))
    acc_x_train = np.nan_to_num(np.concatenate(acc_x_train_list).astype("float32"))
    acc_y_train = np.nan_to_num(np.concatenate(acc_y_train_list).astype("float32"))
    acc_z_train = np.nan_to_num(np.concatenate(acc_z_train_list).astype("float32"))


    ecg_test = np.nan_to_num(np.concatenate(ecg_test_list).astype("float32"))
    ppg_test = np.nan_to_num(np.concatenate(ppg_test_list).astype("float32"))
    acc_x_test = np.nan_to_num(np.concatenate(acc_x_test_list).astype("float32"))
    acc_y_test = np.nan_to_num(np.concatenate(acc_y_test_list).astype("float32"))
    acc_z_test = np.nan_to_num(np.concatenate(acc_z_test_list).astype("float32"))


    dataset_train = ECGDataset(
        skp.minmax_scale(ecg_train, (-1, 1), axis=1),
        skp.minmax_scale(ppg_train, (-1, 1), axis=1),
        skp.minmax_scale(acc_x_train, (-1, 1), axis=1),
        skp.minmax_scale(acc_y_train, (-1, 1), axis=1),
        skp.minmax_scale(acc_z_train, (-1, 1), axis=1)
        
    )
    dataset_test = ECGDataset(
        skp.minmax_scale(ecg_test, (-1, 1), axis=1),
        skp.minmax_scale(ppg_test, (-1, 1), axis=1),
        skp.minmax_scale(acc_x_test, (-1, 1), axis=1),
        skp.minmax_scale(acc_y_test, (-1, 1), axis=1),
        skp.minmax_scale(acc_z_test, (-1, 1), axis=1)
    )

    return dataset_train, dataset_test