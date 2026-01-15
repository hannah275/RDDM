import scipy.io as sio
import struct 

def getBIDMC():
    DATA_PATH_TO_STORE = "../databases/BIDMC/ecg_train_4sec.npy"
    WHERE_DATA_IS_STORED = "../databases/BIDMC/bidmc_data.mat"
    m = sio.loadmat(WHERE_DATA_IS_STORED, squeeze_me=True, struct_as_record=False)
    #print(m)
    for i in m:
        print(i)
    for j in m['data']:
        print("Start")
        print("J")
        print(j)
        print("Fieldnames")
        print(j._fieldnames)
        print("ekg - v")
        print(getattr(getattr(j, 'ekg'), 'v'))
        print("ekg fieldnames")
        print(getattr(j, 'ekg')._fieldnames)
        #print(struct.unpack('mio5', j))
    '''mat_load = [[element for element in upperElement] for upperElement in m['V']]# m['V', 'AVR', 'II']] # insert your fieldname here
    mat_list = [] # create an empty list
    length = 100 # update with the number of values you want/need...
    for i in range(length): # ...or just hardcode it here
        mat_list.append(mat_load[i][0]) # append the values to the list
    np_array = np.array(mat_list) # convert the list to a NumPy array
    int32_array = np_array.astype(np.int32) # convert values to int32
    int32_array # visually confirm that the output is a NumPy array
    PRINT(int32_array)
    print("Finished")'''

getBIDMC()

