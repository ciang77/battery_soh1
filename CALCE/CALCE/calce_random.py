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
data_array6 = soh36.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)
val_y= data_array6.reshape(-1, 1)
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
voltage36 = df36.iloc[:, selected_columns1]

grouped_data = voltage37.groupby('Cycle_Index')['Voltage(V)']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage35.groupby('Cycle_Index')['Voltage(V)']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]

grouped_data6 = voltage36.groupby('Cycle_Index')['Voltage(V)']
cycles_data6 = [group.reset_index(drop=True) for _, group in grouped_data6]

max_length = max(len(sublist) for sublist in cycles_data)

aligned_data = np.zeros((len(cycles_data), max_length))
for i, sublist in enumerate(cycles_data):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data5 = np.zeros((len(cycles_data5), max_length))
for i, sublist in enumerate(cycles_data5):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data5[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data6 = np.zeros((len(cycles_data6), max_length))
for i, sublist in enumerate(cycles_data6):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data6[i] = cs(np.linspace(0, len(sublist) - 1, max_length))


feature = np.array(aligned_data)
feature5 = np.array(aligned_data5)
feature6 = np.array(aligned_data6)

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
encoded_val = encoder.predict(feature6)

non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = encoded_test[:, non_zero_columns_indices5]

non_zero_columns6 = np.any(encoded_val, axis=0)
non_zero_columns_indices6 = np.where(non_zero_columns6)[0]
a6 = encoded_val[:, non_zero_columns_indices6]


# 筛选特征，训练集37测试集35
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh37)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:9]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)

top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh35)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:9]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)

top6 = []
for col_index6 in range(a6.shape[1]):
    corr6 = np.corrcoef(a6[:, col_index6], soh36)[0, 1]
    top6.append((col_index6, corr6))
top6.sort(key=lambda x: abs(x[1]), reverse=True)

top66 = [index for index, _ in top6[:2]]
a6 = np.concatenate([a6[:, index][:, np.newaxis] for index in top66], axis=1)

import numpy as np
from sklearn.neighbors import LocalOutlierFactor



import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

denoised_data = np.zeros_like(a5)

# 对前三个特征进行降噪处理并可视化
plt.figure(figsize=(12, 6))
for i in range(3):  # 只处理前三列数据
    # 构建随机森林模型
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

    # 在带噪声的数据上训练模型
    rf_model.fit(np.arange(a5.shape[0]).reshape(-1, 1), a5[:, i])

    # 使用模型进行预测
    denoised_column = rf_model.predict(np.arange(a5.shape[0]).reshape(-1, 1))

    # 绘制原始数据和降噪后的数据
    plt.subplot(1, 3, i + 1)
    plt.plot(a5[:, i], label='Original Data')
    plt.plot(denoised_column, label='Denoised Data')
    plt.title('Feature {}'.format(i + 1))
    plt.legend()

plt.tight_layout()
plt.show()
