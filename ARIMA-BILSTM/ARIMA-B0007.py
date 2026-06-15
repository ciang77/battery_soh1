import numpy as np
import matplotlib.pyplot as plt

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
plt.rcParams['font.family'] = 'Times New Roman'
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
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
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

selected_columns1 = [0, 3, 4,8]

v7= cvt7[(cvt7['voltage_measured'] > 3.8) & (cvt7['voltage_measured'] <4.05)]
v5= cvt5[(cvt5['voltage_measured'] > 3.6999)  & (cvt5['voltage_measured'] < 4.0)]
v6= cvt6[(cvt6['voltage_measured'] > 3.6999)  & (cvt6['voltage_measured'] < 4.0)]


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

max_temp_idx7 = cvt7.groupby('cycle')['temperature_measured'].idxmax()
f7=cvt7.loc[max_temp_idx7].reset_index(drop=True)
max_Temperature7=f7.iloc[:, 3]
maxt7=f7.iloc[:, 4]

max_temp_idx5 = cvt5.groupby('cycle')['temperature_measured'].idxmax()
f5=cvt5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 3]
maxt5=f5.iloc[:, 4]

max_temp_idx6 = cvt6.groupby('cycle')['temperature_measured'].idxmax()
f6=cvt6.loc[max_temp_idx6].reset_index(drop=True)
max_Temperature6=f6.iloc[:, 3]
maxt6=f6.iloc[:, 4]

def min_max_normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr

maxt5 = min_max_normalize(maxt5)
maxt6 = min_max_normalize(maxt6)
maxt7 = min_max_normalize(maxt7)

pearson1 = maxt5.corr(soh5)
print("等压降时间：", pearson1)
pearson2 = maxt6.corr(soh6)
print("等压降时间：", pearson2)
pearson3 = maxt7.corr(soh7)
print("等压降时间：", pearson3)


starting_point =110

train =maxt5.values[:starting_point]
train_label=soh5.values[:starting_point]

test = maxt5.values[starting_point:]
test_label=soh5.values[starting_point:]

from PyEMD import CEEMDAN

# 初始化 CEEMDAN
ceemdan = CEEMDAN()

# 对测试数据进行 CEEMDAN 分解
imf_test = ceemdan(test, max_imf=3)  # 分解为最多 3 个 IMF
trend_test = imf_test[-1]  # 趋势项是最后一个分量
Imfs_test = imf_test[:-1].T  # 其他分量是 IMFs

# 对测试标签进行 CEEMDAN 分解
imf_test_label = ceemdan(test_label, max_imf=3)
trend_test_label = imf_test_label[-1]
Imfs_test_label = imf_test_label[:-1].T

# 对训练数据进行 CEEMDAN 分解
imf_train = ceemdan(train, max_imf=3)
trend_train = imf_train[-1]
Imfs_train = imf_train[:-1].T

# 对训练标签进行 CEEMDAN 分解
imf_train_label = ceemdan(train_label, max_imf=3)
trend_train_label = imf_train_label[-1]
Imfs_train_label = imf_train_label[:-1].T

'''
# 获取 IMF 和残差
imfs = imf_test[:-1]  # 所有 IMF
residue = imf_test[-1]  # 残差

# 绘制 IMF 和残差
n_imfs = len(imfs)  # IMF 的数量


plt.figure(figsize=(8, 6))
# 绘制每个 IMF
for i, imf in enumerate(imfs):
    plt.subplot(n_imfs + 1, 1, i + 1)
    plt.plot(imf, label=f'IMF {i + 1}')
    plt.legend()
    plt.ylabel(f'IMF {i + 1}')

# 绘制残差
plt.subplot(n_imfs + 1, 1, n_imfs + 1)
plt.plot(residue, label='Residue', color='red')
plt.legend()
plt.ylabel('Residue')
plt.xlabel('Cycle')

# 显示图像
plt.tight_layout()
plt.show()


# 获取 IMF 和残差
imfs1 = imf_train[:-1]  # 所有 IMF
residue2 = imf_train[-1]  # 残差

# 绘制 IMF 和残差
n_imfs = len(imfs1)  # IMF 的数量


plt.figure(figsize=(8, 6))
# 绘制每个 IMF
for i, imf in enumerate(imfs1):
    plt.subplot(n_imfs + 1, 1, i + 1)
    plt.plot(imf, label=f'IMF {i + 1}')
    plt.legend()
    plt.ylabel(f'IMF {i + 1}')

# 绘制残差
plt.subplot(n_imfs + 1, 1, n_imfs + 1)
plt.plot(residue2, label='Residue', color='red')
plt.legend()
plt.ylabel('Residue')
plt.xlabel('Cycle')

# 显示图像
plt.tight_layout()
plt.show()
'''


from sklearn.preprocessing import MinMaxScaler



from sklearn.preprocessing import MinMaxScaler
import dgl
import torch.nn.functional as F
import networkx as nx
from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout

from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam


train_x =np.expand_dims(Imfs_train, axis=-1)
test_x = np.expand_dims(Imfs_test, axis=-1)

train_y=np.expand_dims(Imfs_train_label, axis=-1)
test_y=np.expand_dims(Imfs_test_label, axis=-1)


optimizer = Adam(learning_rate=0.001)
model = Sequential()
model.add(Bidirectional(LSTM(128, return_sequences=False), input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(64, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=100, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle=False)
yhat = model.predict(test_x)

from sklearn.preprocessing import MinMaxScaler
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.linear_model import LinearRegression

from statsmodels.tsa.stattools import adfuller
result = adfuller(trend_train)
print('ADF Statistic:', result[0])
print('p-value:', result[1])

'''
trend_model = ARIMA(trend_train_label, order=(0, 2, 0))  # 参数 (0, 2, 0) 最优
trend_model_fit = trend_model.fit()
trend_pred = trend_model_fit.forecast(steps=len(trend_test))

'''


trend_model = ARIMA(trend_train_label, order=(2, 1, 0), exog=trend_train)  # 参数 (p, d, q)
trend_model_fit = trend_model.fit()
trend_pred = trend_model_fit.forecast(steps=len(trend_test), exog=trend_test)


trend_pred=np.expand_dims(trend_pred, axis=-1)
final=yhat+trend_pred


from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)

rmse = np.sqrt(mean_squared_error(test_label, final))
print('Test RMSE: %.5f' % rmse)
mae = mean_absolute_error(test_label, final)
print('Test MAE: %.5f' % mae)

r_squared1 = r2_score(test_label, final)
print('Test r2: %.5f' % r_squared1)


final = final.flatten()

# 现在可以进行减法操作
ape = np.abs((test_label - final) / test_label)

mape = np.mean(ape)
print('Test MAPE: %.5f' % mape)

from sklearn.metrics import mean_squared_error, mean_absolute_error



plt.figure(figsize=(8, 6))
plt.plot(soh5, '#64C9D4', label='Actual')
plt.plot(range(starting_point, len(soh5)), final, '#EE2928', label='Prediction')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle ', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()

plt.show()