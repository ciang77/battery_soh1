import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from sklearn.neighbors import LocalOutlierFactor
from tensorflow.keras.optimizers import Adam
from keras.layers import Dense, LSTM, SimpleRNN, Dropout

plt.rc('font', family='Times New Roman')

# 从 CSV 文件中读取数据到 DataFrame
df35 = pd.read_csv('C:/data/CS2_35.csv', header=0)
df36 = pd.read_csv('C:/data/CS2_36.csv', header=0)
df37 = pd.read_csv('C:/data/CS2_37.csv', header=0)
df38 = pd.read_csv('C:/data/CS2_38.csv', header=0)


soh35 = pd.read_csv('C:/data/soh35.csv', header=0)
soh36 = pd.read_csv('C:/data/soh36.csv', header=0)
soh37 = pd.read_csv('C:/data/soh37.csv', header=0)
soh38 = pd.read_csv('C:/data/soh38.csv', header=0)

soh36 = soh36.iloc[:, 2]
soh35 = soh35.iloc[:, 2]
soh37=soh37.iloc[:, 2]
soh38=soh38.iloc[:, 2]

df35 = df35[df35['Cycle_Index'] <= 846]
df36 = df36[df36['Cycle_Index'] <= 936]
df37 = df37[df37['Cycle_Index'] <= 972]
df38 = df38[df38['Cycle_Index'] <= 958]

data_array7 = soh37.values
data_array5 = soh35.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)

'''
plt.figure(figsize=(8, 6))
plt.plot(soh35, 'g',  label='soh35')
plt.plot(soh36, 'b',  label='soh36')
plt.plot(soh37, 'k',  label='soh37')
plt.plot(soh38, 'r',  label='soh38')
plt.ylabel('SOH', fontsize = 30)
plt.xlabel('Cycle', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower left', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()
'''

selected_columns1 = [0, 2]
voltage35 = df35.iloc[:, selected_columns1]
voltage37 = df37.iloc[:, selected_columns1]

grouped_data = voltage37.groupby('Cycle_Index')['Voltage(V)']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage35.groupby('Cycle_Index')['Voltage(V)']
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

from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

from keras.models import Model
from keras.layers import Input, Dense
from keras.layers import Input, Conv1D, MaxPooling1D, UpSampling1D
from keras.models import Model

n_inputs = 691
input_layer = Input(shape=(n_inputs,))  # 定义输入维度

e1 = Dense(n_inputs / 2, activation="relu")(input_layer)
e2 = Dense(n_inputs / 4, activation="relu")(e1)
e3 = Dense(n_inputs / 8, activation="relu")(e2)
e4 = Dense(n_inputs / 16, activation="relu")(e3)

# 瓶颈层
encoded = Dense(38, activation="relu")(e4)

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

non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = encoded_test[:, non_zero_columns_indices5]

# 筛选特征，训练集37测试集35
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh37)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:2]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)

top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh35)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:2]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)





import numpy as np
from sklearn.neighbors import LocalOutlierFactor

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm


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

from sklearn.preprocessing import MinMaxScaler
scaler_1 = MinMaxScaler(feature_range=(0, 1))

a7 = scaler_1.fit_transform(a7)
a5 = scaler_1.fit_transform(a5)

a7=torch.FloatTensor(a7)
a5=torch.FloatTensor(a5)

d7=torch.FloatTensor(data_array7)
d5=torch.FloatTensor(data_array5)

edge_index = torch.tensor([[0, 0, 1, 1, 2, 3, 3],
                               [1, 3, 0, 3, 3, 0, 2]])
edge_index = torch.LongTensor(edge_index)
graphs = []
temp = Data(x=a7.T, y=d7, edge_index=edge_index)
graphs.append(temp)