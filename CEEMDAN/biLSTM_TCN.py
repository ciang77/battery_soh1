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


train =dyj6.values
train_label=soh6.values

test = dyj7.values
test_label=soh7.values

emd = EMD()

imf_test = emd.emd(test,max_imf = 3)
trend_test = imf_test[-1]
Imfs_test = imf_test[:-1].T

imf_test_label = emd.emd(test_label,max_imf = 3)
trend_test_label = imf_test_label[-1]
Imfs_test_label = imf_test_label[:-1].T


imf_train = emd.emd(train,max_imf = 3)
trend_train = imf_train[-1]
Imfs_train = imf_train[:-1].T

imf_train_label = emd.emd(train_label,max_imf = 3)
trend_train_label = imf_train_label[-1]
Imfs_train_label = imf_train_label[:-1].T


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

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional
from tensorflow.keras.optimizers import Adam



optimizer = Adam(learning_rate=0.002)
model = Sequential()
model.add(Bidirectional(LSTM(128, return_sequences=False), input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(64, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=100, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle=False)
yhat = model.predict(test_x)



#  TCN预测RES


def min_max_normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr

trend_train = min_max_normalize(trend_train)
trend_test = min_max_normalize(trend_test)

'''
# 对训练集的趋势分量进行训练
trend_model = LinearRegression()
trend_model.fit(trend_train.reshape(-1, 1), trend_train_label)
'''
'''
# 使用随机森林进行预测
from sklearn.ensemble import RandomForestRegressor
trend_model = RandomForestRegressor(n_estimators=20)
trend_model.fit(trend_train.reshape(-1, 1), trend_train_label)
'''

'''
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 添加多项式特征
poly = PolynomialFeatures(degree=2)  # degree=2 表示二次多项式
trend_train_poly = poly.fit_transform(trend_train.reshape(-1, 1))

# 训练模型
trend_model = LinearRegression()
trend_model.fit(trend_train_poly, trend_train_label)
'''

import numpy as np

trend_train=np.expand_dims(trend_train, axis=-1)
trend_test=np.expand_dims(trend_test, axis=-1)
trend_train_label=np.expand_dims(trend_train_label, axis=-1)
trend_test_label=np.expand_dims(trend_test_label, axis=-1)


train_x1 =np.expand_dims(trend_train, axis=-1)
test_x1 = np.expand_dims(trend_test, axis=-1)
train_y1=np.expand_dims(trend_train_label, axis=-1)
test_y1=np.expand_dims(trend_test_label, axis=-1)


from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

optimizer = Adam(learning_rate=0.001)
from tensorflow.keras import layers, models

model = models.Sequential()
model.add(layers.Conv1D(64, 3, activation='relu', padding='causal', dilation_rate=2, input_shape=(train_x1.shape[1], train_x1.shape[2])))
model.add(layers.Conv1D(128, 3, activation='relu', padding='causal', dilation_rate=4))
model.add(layers.Conv1D(256, 3, activation='relu', padding='causal', dilation_rate=8))
model.add(layers.Flatten())
model.add(layers.Dropout(0.5))  # Dropout
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history1 = model.fit(train_x1, train_y1, epochs=80, batch_size=16, validation_data=(test_x1, test_y1), verbose=1, shuffle=False)
yhat2 = model.predict(test_x1)




final=yhat+yhat2



from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)

rmse = np.sqrt(mean_squared_error(soh7, final))
print('Test RMSE: %.5f' % rmse)
mae = mean_absolute_error(soh7, final)
print('Test MAE: %.5f' % mae)

r_squared1 = r2_score(soh7, final)
print('Test r2: %.5f' % r_squared1)


final = final.flatten()

# 现在可以进行减法操作
ape = np.abs((soh7 - final) / soh7)

mape = np.mean(ape) * 100
print('Test MAPE: %.5f' % mape)




plt.figure(figsize=(8, 6))

plt.plot(soh7, '#64C9D4', label='Actual')
plt.plot(final, '#EE2928', label='Prediction')

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle ', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/result.svg', dpi=300, bbox_inches='tight')
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error