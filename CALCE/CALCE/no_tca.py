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
# 2capacity 3soh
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

top77 = [index for index, _ in top7[:2]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)

top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh35)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:2]]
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

def outlier_fix(data, k=4):
    repaired_data = np.copy(data)

    # 对每一列进行异常点检测和修复
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOF 算法进行异常点检测
        lof = LocalOutlierFactor(n_neighbors=5)
        outliers = lof.fit_predict(col_data.reshape(-1, 1))

        # 提取正常数据点
        normal_indices = np.where(outliers != -1)[0]
        normal_values = col_data[normal_indices]

        # 对异常点进行修复
        for i, outlier in enumerate(outliers):
            if outlier == -1:
                distances = np.abs(normal_indices - i)
                nearest_indices = normal_indices[np.argsort(distances)[:k]]
                nearest_values = col_data[nearest_indices]
                median_value = np.median(nearest_values)
                repaired_data[i, col] = median_value

    return repaired_data

a55 = outlier_fix(a5)
a77 = outlier_fix(a7)
a66 = outlier_fix(a6)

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


from sklearn.preprocessing import MinMaxScaler
import scipy.linalg
import numpy as np
from sklearn import metrics

import scipy.linalg
import sklearn.metrics
scaler_1 = MinMaxScaler(feature_range=(0, 1))

a7 = scaler_1.fit_transform(a77)
a5 = scaler_1.fit_transform(a55)
a6 = scaler_1.fit_transform(a66)



train_x = np.expand_dims(a7, axis=-1)
test_x = np.expand_dims(a5 , axis=-1)
val_x = np.expand_dims(a6 , axis=-1)

###
model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

reduce_lr = tf.keras.callbacks.LearningRateScheduler(lambda x: 1e-3 * 0.90 ** x)

model.compile(optimizer=tf.keras.optimizers.Adam(), loss='mae')
history = model.fit(train_x, train_y, epochs=50, batch_size=16, validation_data=(val_x, val_y), callbacks=[reduce_lr],
                    verbose=1,
                    shuffle=False)

yhat = model.predict(test_x)

plt.figure(figsize=(8, 6))
plt.plot(yhat, '#EE2928', label='Prediction')
plt.plot(test_y, '#A55BA4', label='Actual')
#plt.plot(train_y,  label='train', color='g')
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
