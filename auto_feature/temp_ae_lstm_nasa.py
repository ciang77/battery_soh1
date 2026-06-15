import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
import matplotlib.pyplot as plt
from keras.models import Model
from keras.layers import Input, Dense, LSTM, Conv1D, Dropout, Bidirectional, Multiply
from keras.models import Model
from sklearn.neighbors import LocalOutlierFactor
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import dgl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt
import dgl.nn as dglnn
import dgl.function as fn
from sklearn.preprocessing import MinMaxScaler
import dgl
import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
import os
from random import seed
from sklearn.metrics import r2_score
import numpy as np

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam

from tensorflow.python.keras import Input
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from keras.models import Model
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import CubicSpline
SINGLE_ATTENTION_VECTOR = False
plt.rc('font', family='Times New Roman')

def load_data(battery):
    mat = loadmat('D:/pycharm/1DCNN-LSTM/' + battery + '.mat')
    counter = 0
    dataset = []

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'charge':
            ambient_temperature = row['ambient_temperature'][0][0]

            data = row['data']

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                voltage_measured = data[0][0]['Voltage_measured'][0][j]
                current_measured = data[0][0]['Current_measured'][0][j]
                temperature_measured = data[0][0]['Temperature_measured'][0][j]
                current_charge = data[0][0]['Current_charge'][0][j]
                voltage_charge = data[0][0]['Voltage_charge'][0][j]
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature,
                                voltage_measured, current_measured,
                                temperature_measured, current_charge,
                                voltage_charge, Time])

            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'voltage_measured', 'current_measured',
                                       'temperature_measured', 'current_charge',
                                       'voltage_charge', 'Time'])

    return dataset_df

B0005 = load_data('B0005')
B0007 = load_data('B0007')

selected_columns = [0, 2, 3, 4, 7]
hvt7 = B0007.iloc[:, selected_columns]
hvt5 = B0005.iloc[:, selected_columns]

hvt7 = hvt7[(hvt7['cycle'] != 33) & (hvt7['cycle'] != 170) & (hvt7['cycle'] != 1)]
hvt5 = hvt5[(hvt5['cycle'] != 33) & (hvt5['cycle'] != 170) & (hvt7['cycle'] != 1)]

import pandas as pd


def filter_temperature_above_30(df, cycle_col='cycle', temperature_col='temperature_measurede', threshold=30, num_cycles=30):
    first_30_cycles = df[df[cycle_col] <= num_cycles]
    filtered_data = first_30_cycles[first_30_cycles[temperature_col] > threshold]
    filtered_data_indices = filtered_data.index
    df = df.drop(filtered_data_indices)
    return df

hvt7 = filter_temperature_above_30(hvt7, cycle_col='cycle', temperature_col='temperature_measured', threshold=30,
                                          num_cycles=30)
hvt5 = filter_temperature_above_30(hvt5, cycle_col='cycle', temperature_col='temperature_measured', threshold=29,
                                          num_cycles=30)

selected_columns1 = [0, 3]
voltage7 = hvt7.iloc[:, selected_columns1]
voltage5 = hvt5.iloc[:, selected_columns1]

grouped_data = voltage7.groupby('cycle')['temperature_measured']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage5.groupby('cycle')['temperature_measured']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]

def find_maxima(series):
    maxima_indices = []
    for i in range(1, len(series) - 1):
        if series[i] > series[i - 1] and series[i] > series[i + 1]:
            maxima_indices.append(i)
    return maxima_indices
def find_global_maximum(series_list):
    global_max_indices = [maxima[np.argmax(series[maxima])] for series in series_list for maxima in [find_maxima(series)]]
    return global_max_indices
def extract_data_from_global_maximum(series_list, global_max_indices):
    extracted_data = []
    for i, global_max_index in enumerate(global_max_indices):
        extracted_data.append(series_list[i][global_max_index:])
    return extracted_data

maxima = [find_maxima(series) for series in cycles_data]
global_maxima = find_global_maximum(cycles_data)
extracted_data = extract_data_from_global_maximum(cycles_data, global_maxima)

maxima5 = [find_maxima(series) for series in cycles_data5]
global_maxima5 = find_global_maximum(cycles_data5)
extracted_data5 = extract_data_from_global_maximum(cycles_data5, global_maxima5)


'''
fig, axs = plt.subplots(2, 1, figsize=(10, 12))


for i, series in enumerate(cycles_data[:166]):
    axs[0].plot(series, label=f'Original Series {i+1}', linestyle='--')

axs[0].set_title('Original Data (First 30 Cycles)')
axs[0].set_xlabel('Index')
axs[0].set_ylabel('Value')


# 绘制提取后的数据
for i, series in enumerate(extracted_data[:166]):
    axs[1].plot(series, label=f'Extracted Series {i+1}', linewidth=2)

axs[1].set_title('Extracted Data (First 30 Cycles)')
axs[1].set_xlabel('Index')
axs[1].set_ylabel('Value')

plt.tight_layout()  # 自动调整子图布局，防止重叠
plt.show()


fig, axs = plt.subplots(2, 1, figsize=(10, 12))
for i, series in enumerate(cycles_data5[:166]):
    axs[0].plot(series, label=f'Original Series {i+1}', linestyle='--')

axs[0].set_title('Original Data (First 30 Cycles)')
axs[0].set_xlabel('Index')
axs[0].set_ylabel('Value')


# 绘制提取后的数据
for i, series in enumerate(extracted_data5[:166]):
    axs[1].plot(series, label=f'Extracted Series {i+1}', linewidth=2)

axs[1].set_title('Extracted Data (First 30 Cycles)')
axs[1].set_xlabel('Index')
axs[1].set_ylabel('Value')

plt.tight_layout()  # 自动调整子图布局，防止重叠
plt.show()
'''



'''
#剔除异常值
plt.figure(figsize=(10, 6))
for i, series in enumerate(extracted_data):
    plt.plot(series, label=f'Extracted Series {i+1}', linewidth=2)

plt.xlabel('Index', fontsize = 30)
plt.ylabel('Value', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa1.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.show()


plt.figure(figsize=(10, 6))
for i, series in enumerate(extracted_data5):
    plt.plot(series, label=f'Extracted Series {i+1}', linewidth=2)

plt.xlabel('Index', fontsize = 30)
plt.ylabel('Value', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa2.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.show()
'''

def filter_series_list(series_list, lower_bound=26, upper_bound=28):
    filtered_series_list = []
    for series in series_list:
        filtered_series = series[(series >= lower_bound) & (series <= upper_bound)]
        filtered_series_list.append(filtered_series)
    return filtered_series_list

extracted_data = filter_series_list(extracted_data, lower_bound=26, upper_bound=28)
extracted_data5 = filter_series_list(extracted_data5, lower_bound=26, upper_bound=28)

# 选取相关性较强的片段
plt.figure(figsize=(10, 6))
for i, series in enumerate(extracted_data):
    plt.plot(series, label=f'Extracted Series {i+1}', linewidth=2)

plt.xlabel('Index', fontsize = 30)
plt.ylabel('Value', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa1.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.show()
plt.figure(figsize=(10, 6))
for i, series in enumerate(extracted_data5):
    plt.plot(series, label=f'Extracted Series {i+1}', linewidth=2)

plt.xlabel('Index', fontsize = 30)
plt.ylabel('Value', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa2.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.show()


# 三次样条插值
max_length = max(len(sublist) for sublist in extracted_data)
aligned_data = np.zeros((len(extracted_data), max_length))
for i, sublist in enumerate(extracted_data):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data5 = np.zeros((len(extracted_data5), max_length))
for i, sublist in enumerate(extracted_data5):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data5[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

feature = np.array(aligned_data)
feature5 = np.array(aligned_data5)

'''
# 三次样条插值,对齐长度之后
plt.figure(figsize=(8, 6))
for i in range(len(feature)):
    plt.plot(feature[i], label=f'Row {i+1}')

plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i in range(len(feature5)):
    plt.plot(feature[i], label=f'Row {i+1}')

plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

'''
soh7 = pd.read_csv('D:/desktop/AE/data/nasa7_soh.csv')
soh7 = soh7['capacity']
soh5 = pd.read_csv('D:/desktop/AE/data/nasa5_soh.csv')
soh5 = soh5['capacity']

data_array7 = soh7.values
data_array5 = soh5.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)

from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

from keras.models import Model
from keras.layers import Input, Dense
from keras.layers import Input, Conv1D, MaxPooling1D, UpSampling1D
from keras.models import Model

#n_inputs = 2916
n_inputs = 811
input_layer = Input(shape=(n_inputs,))  # 定义输入维度

e1 = Dense(n_inputs/8, activation="relu")(input_layer)
e2 = Dense(n_inputs/16, activation="relu")(e1)
e3 = Dense(n_inputs/32, activation="relu")(e2)
e4 = Dense(n_inputs/64, activation="relu")(e3)

# 瓶颈层
encoded = Dense(10, activation="relu")(e4)

# decoder
d0 = Dense(n_inputs/64, activation="sigmoid")(encoded)
d1 = Dense(n_inputs/32, activation="sigmoid")(d0)
d2 = Dense(n_inputs/16, activation="sigmoid")(d1)
decoded = Dense(n_inputs/8, activation="sigmoid")(d2)
output = Dense(n_inputs, activation='linear')(decoded)

autoencoder = Model(input_layer, output)
encoder = Model(input_layer, encoded)
# autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])
# autoencoder.fit(feature, feature, validation_data=(feature5, feature5), epochs=20, batch_size=25, shuffle=True, verbose=2)


encoded_train = encoder.predict(feature)
encoded_test = encoder.predict(feature5)



non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = encoded_test[:, non_zero_columns_indices5]


def outlier_fix(data):
    repaired_data = np.copy(data)
    for col in range(data.shape[1]):
        col_data = data[:, col]
        lof = LocalOutlierFactor(n_neighbors=5)
        outliers = lof.fit_predict(col_data.reshape(-1, 1))

        # 获取正常数据点
        col_normal = col_data[outliers != -1]
        x_normal = np.arange(len(col_data))[outliers != -1]

        # 对正常数据点建立三次样条插值函数
        spline = CubicSpline(x_normal, col_normal)

        # 对异常点进行修复
        for i, outlier in enumerate(outliers):
            if outlier == -1:
                repaired_data[i, col] = spline(i)

    return repaired_data

a55 = outlier_fix(a5)
a77 = outlier_fix(a7)

scaler = MinMaxScaler()
a7 = scaler.fit_transform(a7)
a5 = scaler.fit_transform(a5)

a77 = scaler.fit_transform(a77)
a55 = scaler.fit_transform(a55)

plt.figure(figsize=(8, 6))
plt.plot(a7[:, 0], 'r', label='source_data')
plt.plot(a77[:, 0], 'g', label='outlier_fix_data')
plt.ylabel('Value', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa3.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(a5[:, 0], 'r', label='source_data')
plt.plot(a55[:, 0], 'g', label='outlier_fix_data')
plt.ylabel('Value', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa4.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(a7, 'r', label='source_data')
plt.plot(a77, 'g', label='outlier_fix_data')
plt.ylabel('Value', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()


train_x = a77.reshape(a77.shape[0], a77.shape[1], 1)
test_x = a55.reshape(a55.shape[0], a55.shape[1], 1)

optimizer = Adam(lr=0.005)

model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=100, batch_size=8, validation_data=(test_x, test_y), verbose=1,
                    shuffle=False)

yhat = model.predict(test_x)

plt.figure(figsize=(8, 6))
plt.plot(yhat, '#EE2928', label='Prediction')
plt.plot(test_y, '#A55BA4', label='Actual')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(test_y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_y, yhat)
print('Test MAE: %.3f' % mae)

