import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
from sklearn.neighbors import LocalOutlierFactor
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
import numpy as np
from scipy.interpolate import interp1d
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam
from scipy.interpolate import CubicSpline
from tensorflow.python.keras import Input
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from keras.models import Model
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf

seed_value = 42
tf.random.set_seed(seed_value)

SINGLE_ATTENTION_VECTOR = False

plt.rc('font', family='Times New Roman')

df34 = pd.read_csv('D:/desktop/result/source/ch34.csv')
df42 = pd.read_csv('D:/desktop/result/source/ch42.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1284)]

result34 = df34.groupby('Cycle_Index').last().reset_index()
result42 = df42.groupby('Cycle_Index').last().reset_index()

capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)

capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)

charge34 = df34[(df34['Charge_Capacity']<= 1.0001)&(df34['Discharge_Capacity']<= 0.00001)]
charge42 = df42[(df42['Charge_Capacity']<= 1.0001)&(df42['Discharge_Capacity']<= 0.00001)]

#charge34 = charge34[(charge34['Voltage']>=2.8)&(charge34['Voltage']<= 3.2)]
#charge42 = charge42[(charge42['Voltage']>= 2.8)&(charge42['Voltage']<= 3.2)]

selected_columns = [0,1,5,6,7]
t34=charge34.iloc[:, selected_columns]
t42=charge42.iloc[:, selected_columns]

selected_columns1 = [2,4]
voltage34=t34.iloc[:,selected_columns1]
voltage42=t42.iloc[:,selected_columns1]

def find_valid_segments(df, cycle_col='cycle', voltage_col='voltage', lower_bound=3.2, upper_bound=3.5):
    valid_segments = []

    for cycle, group in df.groupby(cycle_col):
        # 找到指定范围内的 voltage
        mask = (group[voltage_col] >= lower_bound) & (group[voltage_col] <= upper_bound)
        segment = group[mask][voltage_col].values

        if (segment[1:] < segment[:-1]).any():
            # 如果存在下降趋势，则去除下降点及其后面的值
            min_index = np.where(segment[1:] < segment[:-1])[0][0]
            segment = segment[:min_index + 1]

        valid_segments.append(segment)

    return valid_segments


lower_bound = 3.2
upper_bound = 3.5

valid_segments34 = find_valid_segments(voltage34, cycle_col='Cycle_Index', voltage_col='Voltage', lower_bound=lower_bound,
                                     upper_bound=upper_bound)
valid_segments42 = find_valid_segments(voltage42, cycle_col='Cycle_Index', voltage_col='Voltage', lower_bound=lower_bound,
                                     upper_bound=upper_bound)

cycles_data =valid_segments42
cycles_data5 =valid_segments34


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
'''
data_array7 = soh42.values
data_array5= soh34.values
train_y=data_array7.reshape(-1, 1)
test_y=data_array5.reshape(-1, 1)

from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

from keras.models import Model
from keras.layers import Input, Dense
from keras.layers import Input, Conv1D, MaxPooling1D, UpSampling1D
from keras.models import Model



n_inputs = 71
input_layer = Input(shape=(n_inputs,))  # 定义输入维度

e1 = Dense(n_inputs/2, activation="relu")(input_layer)
e2 = Dense(n_inputs/4, activation="relu")(e1)
# 瓶颈层
encoded = Dense(10, activation="relu")(e2)
# decoder
d0 = Dense(n_inputs/4, activation="sigmoid")(encoded)
decoded = Dense(n_inputs/2, activation="sigmoid")(d0)
output = Dense(n_inputs, activation='linear')(decoded)

autoencoder = Model(input_layer, output)
encoder = Model(input_layer, encoded)
#autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])
#autoencoder.fit(feature, feature, validation_data=(feature5, feature5), epochs=20, batch_size=25, shuffle=True, verbose=2)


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


def outlier_fix(data):
    repaired_data = np.copy(data)

    # 对每一列进行异常点检测和修复
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOF 算法进行异常点检测
        lof = LocalOutlierFactor(n_neighbors=10)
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

def smooth_2d_array(data, frac=0.2):
    """
    对二维数组的每列数据进行平滑处理

    参数:
    data (numpy.ndarray): 二维数组
    frac (float): LOWESS 平滑中使用的数据比例，默认为 0.2

    返回:
    smoothed_data (numpy.ndarray): 平滑后的二维数组
    """

    smoothed_data = np.copy(data)

    # 对每一列进行平滑处理
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOWESS 方法对每列数据进行平滑处理
        ldyj42 = sm.nonparametric.lowess(col_data, np.arange(len(col_data)), frac=frac)
        sdyj42 = pd.DataFrame(ldyj42, index=np.arange(len(col_data)), columns=['Index', 'Smoothed'])
        smoothed_col = sdyj42['Smoothed'].values

        # 将平滑后的数据替换原始数据
        smoothed_data[:, col] = smoothed_col

    return smoothed_data

a55= outlier_fix(a5)
a77= outlier_fix(a7)

a555=smooth_2d_array(a55,frac=0.2)
a777=smooth_2d_array(a77,frac=0.2)

plt.figure(figsize=(8, 6))
plt.plot(a7[:, 0], 'r',  label='source_data')
plt.plot(a77[:, 0], 'g',  label='outlier_fix_data')
plt.plot(a777[:, 0], 'k',  label='smooth_data')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(a5, '#A55BA4',  label='test')
plt.plot(a55, '#EE2928',  label='test')
plt.plot(a555, 'k',  label='test')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()


train_x=a777.reshape(a777.shape[0],a777.shape[1],1)
test_x=a555.reshape(a555.shape[0], a555.shape[1],1)

optimizer = Adam(lr=0.003)

model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mae', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=100, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle = False)

yhat = model.predict(test_x)

plt.plot(yhat, '#EE2928',  label='Prediction')
plt.plot(test_y, '#A55BA4',  label='Actual')
plt.ylabel('SOH(%)', fontsize = 20)
plt.xlabel('Cycle Num', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(test_y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_y, yhat)
print('Test MAE: %.3f' % mae)
