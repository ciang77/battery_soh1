import pandas as pd
import numpy as np
import seaborn as sns
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'


from PyEMD import EMD ,Visualisation

from statsmodels.tsa.arima.model import ARIMA
from numpy.linalg import LinAlgError
from pandas import Series

import warnings
warnings.filterwarnings(action = 'ignore')

import statsmodels.api as sm



import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *

SINGLE_ATTENTION_VECTOR = False
def create_dataset(dataset, look_back):
    '''
    Processing the data
    '''
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]

        dataX.append(a)
        dataY.append(dataset[i + look_back, :])
    TrainX = np.array(dataX)
    Train_Y = np.array(dataY)

    return TrainX, Train_Y

def NormalizeMult(data):
    # normalize used for denormalization
    data = np.array(data)
    normalize = np.arange(2 * data.shape[1], dtype='float64')

    normalize = normalize.reshape(data.shape[1], 2)
    print(normalize.shape)
    for i in range(0, data.shape[1]):
        # Column i
        list = data[:, i]
        listlow, listhigh = np.percentile(list, [0, 100])
        # print(i)
        normalize[i, 0] = listlow
        normalize[i, 1] = listhigh
        delta = listhigh - listlow
        if delta != 0:
            # Row j
            for j in range(0, data.shape[0]):
                data[j, i] = (data[j, i] - listlow) / delta
    return data, normalize

def load_data(battery):
    mat = loadmat('D:/pycharm/1DCNN-LSTM/' + battery + '.mat')
    counter = 0
    dataset = []
    capacity_data = []

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'discharge':
            ambient_temperature = row['ambient_temperature'][0][0]

            data = row['data']
            capacity = data[0][0]['Capacity'][0][0]

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                voltage_measured = data[0][0]['Voltage_measured'][0][j]
                current_measured = data[0][0]['Current_measured'][0][j]
                temperature_measured = data[0][0]['Temperature_measured'][0][j]
                current_load = data[0][0]['Current_load'][0][j]
                voltage_load = data[0][0]['Voltage_load'][0][j]
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature, capacity,
                                voltage_measured, current_measured,
                                temperature_measured, current_load,
                                voltage_load, Time])

            capacity_data.append([counter + 1, ambient_temperature, capacity])
            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'capacity', 'voltage_measured',
                                       'current_measured', 'temperature_measured',
                                       'current_load', 'voltage_load', 'Time'])

    capacity_data_df = pd.DataFrame(data=capacity_data,
                                    columns=['cycle', 'ambient_temperature',
                                             'capacity'])
    grouped_data = dataset_df.groupby(['cycle'])
    average_data = grouped_data[['voltage_measured', 'capacity', 'current_measured', 'temperature_measured',
                                 'current_load', 'voltage_load', 'Time']].mean().reset_index()

    # 随机保留一行并删除其余重复行
    # dataset_df = dataset_df.sample(frac=1)  # Shuffle the rows
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'])
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    return [dataset_df, capacity_data_df]
from sklearn.preprocessing import MinMaxScaler
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()
B0005, cap5 = load_data('B0005')
B0006, cap6 = load_data('B0006')
B0007, cap7 = load_data('B0007')
selected_columns = [0, 2, 3, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

v7= cvt7[(cvt7['voltage_measured'] > 3.6999) & (cvt7['voltage_measured'] <3.9)]
v5= cvt5[(cvt5['voltage_measured'] >  3.6999) & (cvt5['voltage_measured'] <3.9)]
v6= cvt6[(cvt6['voltage_measured'] >  3.6999) & (cvt6['voltage_measured'] <3.9)]


last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]
last_v6 = v6.groupby('cycle').last().reset_index()
last_vt6 = last_v6.iloc[:, 4]

dyj7 = last_vt7
dyj5 = last_vt5
dyj6 = last_vt6

capacity7=last_v7.iloc[:, 1]
capacity5=last_v5.iloc[:, 1]
capacity6=last_v6.iloc[:, 1]

first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)





starting_point = 100


soh_list = soh6

train = soh_list
test = soh_list[starting_point:]




emd = EMD()
emd.emd(train.values,max_imf = 3)

imfs, res = emd.get_imfs_and_residue()
print(imfs.shape,res.shape)






vis = Visualisation()
t = range(len(train))

vis.plot_imfs(imfs = imfs, residue = res, t = t, include_residue = True)
#vis.show()

plt.figure(figsize=(8, 6))
'''
# 绘制原始信号
plt.subplot(len(imfs) + 2, 1, 1)
plt.plot(t, train, '#6DBD44')
plt.title("Feature")
plt.xlabel("Cycle")
plt.ylabel("Amplitude")

# 绘制每个 IMF
for i, imf in enumerate(imfs):
    plt.subplot(len(imfs) + 2, 1, i + 2)
    plt.plot(t, imf, '#64C9D4')
    plt.title(f"IMF {i + 1}")
    plt.xlabel("Cycle")
    plt.ylabel("Amplitude")

# 绘制残差
plt.subplot(len(imfs) + 2, 1, len(imfs) + 2)
plt.plot(t, res, '#EE2928')
plt.title("Residue")
plt.xlabel("Cycle")
plt.ylabel("Amplitude")

# 调整布局
plt.tight_layout()
plt.savefig('D:/desktop/B0006_dyj.svg', dpi=300, bbox_inches='tight')
plt.show()
'''

# 绘制原始信号
plt.subplot(len(imfs) + 2, 1, 1)
plt.plot(t, train, '#6DBD44')
plt.title("SOH")
plt.xlabel("Cycle")
plt.ylabel("Amplitude")

# 绘制每个 IMF
for i, imf in enumerate(imfs):
    plt.subplot(len(imfs) + 2, 1, i + 2)
    plt.plot(t, imf, '#64C9D4')
    plt.title(f"IMF {i + 1}")
    plt.xlabel("Cycle")
    plt.ylabel("Amplitude")

# 绘制残差
plt.subplot(len(imfs) + 2, 1, len(imfs) + 2)
plt.plot(t, res, '#EE2928')
plt.title("Residue")
plt.xlabel("Cycle")
plt.ylabel("Amplitude")

# 调整布局
plt.tight_layout()
plt.savefig('D:/desktop/B0006_soh.svg', dpi=300, bbox_inches='tight')
plt.show()