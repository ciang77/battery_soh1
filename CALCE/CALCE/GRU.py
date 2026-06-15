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

hvt7 = hvt7[(hvt7['voltage_measured'] >= 3.9) & (hvt7['voltage_measured'] <= 4.15)]
hvt5 = hvt5[(hvt5['voltage_measured'] >= 3.9) & (hvt5['voltage_measured'] <= 4.15)]

selected_columns1 = [0, 1]
voltage7 = hvt7.iloc[:, selected_columns1]
voltage5 = hvt5.iloc[:, selected_columns1]

grouped_data = voltage7.groupby('cycle')['voltage_measured']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage5.groupby('cycle')['voltage_measured']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]

max_length = max(len(sublist) for sublist in cycles_data)
aligned_data = np.zeros((len(cycles_data), max_length))
for i, sublist in enumerate(cycles_data):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data5 = np.zeros((len(cycles_data5), max_length))
for i, sublist in enumerate(cycles_data5):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data5[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

feature = np.array(aligned_data)
feature5 = np.array(aligned_data5)

'''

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
    plt.plot(feature5[i], label=f'Row {i+1}')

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

n_inputs = 938
input_layer = Input(shape=(n_inputs,))  # 定义输入维度
e1 = Dense(n_inputs / 2, activation="relu")(input_layer)
e2 = Dense(n_inputs / 4, activation="relu")(e1)
e3 = Dense(n_inputs / 8, activation="relu")(e2)
e4 = Dense(n_inputs / 16, activation="relu")(e3)

# 瓶颈层
encoded = Dense(40, activation="relu")(e4)

# decoder
d0 = Dense(n_inputs / 16, activation="sigmoid")(encoded)
d1 = Dense(n_inputs / 8, activation="sigmoid")(d0)
d2 = Dense(n_inputs / 4, activation="sigmoid")(d1)
decoded = Dense(n_inputs / 2, activation="sigmoid")(d2)
output = Dense(n_inputs, activation='linear')(decoded)

autoencoder = Model(input_layer, output)
encoder = Model(input_layer, encoded)
# autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])
# autoencoder.fit(feature, feature, validation_data=(feature5, feature5), epochs=20, batch_size=25, shuffle=True, verbose=2)


encoded_train = encoder.predict(feature)
encoded_test = encoder.predict(feature5)

scaler = MinMaxScaler()
normalized_features_test = scaler.fit_transform(encoded_test)
normalized_features_train = scaler.fit_transform(encoded_train)

non_zero_columns = np.any(normalized_features_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = normalized_features_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(normalized_features_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = normalized_features_test[:, non_zero_columns_indices5]


# 筛选特征，训练集37测试集35
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh7)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:3]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)

top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh5)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:3]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

def outlier_fix(data, k=3,std_factor=1.2):
    repaired_data = np.copy(data)

    # 对每一列进行异常点检测和修复
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOF 算法进行异常点检测
        lof = LocalOutlierFactor(n_neighbors=6)
        outliers = lof.fit_predict(col_data.reshape(-1, 1))

        # 提取正常数据点
        normal_indices = np.where(outliers != -1)[0]

        # 对异常点进行修复
        for i, outlier in enumerate(outliers):
            if outlier == -1:
                distances = np.abs(normal_indices - i)
                nearest_indices = normal_indices[np.argsort(distances)[:k]]
                nearest_values = col_data[nearest_indices]
                mean_value = np.mean(nearest_values)
                std_value = np.std(nearest_values)
                lower_bound = mean_value - std_factor * std_value
                upper_bound = mean_value + std_factor * std_value
                repaired_data[i, col] = np.clip(col_data[i], lower_bound, upper_bound)

    return repaired_data

a55 = outlier_fix(a5,k=5)
a77 = outlier_fix(a7,k=5)
'''
plt.figure(figsize=(8, 6))
plt.plot(a7[:, 0], 'r', label='source_data')
plt.plot(a77[:, 0], 'k', label='outlier_fix_data')
plt.ylabel('Value', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower right', fontsize=25, framealpha=0, handlelength=1, handleheight=1)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(a5[:, 0], 'r', label='test')
plt.plot(a55[:, 0], 'k', label='test')
plt.ylabel('Value', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''

from sklearn.preprocessing import MinMaxScaler
import scipy.linalg
import numpy as np
from sklearn import metrics

import scipy.linalg
import sklearn.metrics
scaler_1 = MinMaxScaler(feature_range=(0, 1))

a7 = scaler_1.fit_transform(a77)
a5 = scaler_1.fit_transform(a55)


train_x = np.expand_dims(a77, axis=-1)
test_x = np.expand_dims(a55 , axis=-1)



import torch
import torch.nn as nn


class GRU(nn.Module):
    '''
    input shape: (N,4,128)
    '''

    def __init__(self):
        super(GRU, self).__init__()
        self.net = nn.GRU(input_size=4,hidden_size=128,num_layers=2,batch_first=True)
        self.predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        '''
        :param x: (N,4,128)
        :return:
        '''

        x = x.transpose(1, 2)
        embed, _ = self.net(x)
        out = embed[:, -1, :]
        pred = self.predictor(out)
        return pred

a7_train_tensor = torch.tensor(a7, dtype=torch.float32).unsqueeze(2)
y7_train_tensor = torch.tensor(data_array7, dtype=torch.float32)
a5_test_tensor = torch.tensor(a5, dtype=torch.float32).unsqueeze(2)

# 创建模型实例
net = GRU(input_size=3, hidden_size=128, num_layers=2)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

# 训练模型
num_epochs = 100
for epoch in range(num_epochs):
    net.train()
    optimizer.zero_grad()
    outputs = net(a7_train_tensor)
    loss = criterion(outputs.squeeze(), y7_train_tensor)
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item()}')

# 测试模型
net.eval()
with torch.no_grad():
    outputs = net(a5_test_tensor)
    print(outputs)