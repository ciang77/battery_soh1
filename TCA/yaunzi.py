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
plt.rc('font', family='Times New Roman')

### 导入数据
df34 = pd.read_csv('D:/desktop/AE/data/ch38.csv')
df42 = pd.read_csv('D:/desktop/AE/data/ch16.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 541)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 667)]

result34 = df34.groupby('Cycle_Index').last().reset_index()
result42 = df42.groupby('Cycle_Index').last().reset_index()

capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)

capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)
'''
plt.figure(figsize=(8, 6))
plt.plot(capacity34, '#EE2928', label='38')
plt.plot(capacity42, '#A55BA4', label='16')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''
charge34 = df34[(df34['Charge_Capacity']<= 1.0001)&(df34['Discharge_Capacity']<= 0.00001)]
charge42 = df42[(df42['Charge_Capacity']<= 1.0001)&(df42['Discharge_Capacity']<= 0.00001)]

selected_columns = [0,1,5,6,7]
t34=charge34.iloc[:, selected_columns]
t42=charge42.iloc[:, selected_columns]

selected_columns1 = [2,4]
voltage34=t34.iloc[:,selected_columns1]
voltage42=t42.iloc[:,selected_columns1]

'''
grouped_data = voltage42.groupby('Cycle_Index')['Voltage']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage34.groupby('Cycle_Index')['Voltage']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]

feature = np.array(cycles_data)
feature5 = np.array(cycles_data5)

plt.figure(figsize=(8, 6))
for i in range(len(feature)):
    plt.plot(feature[i], label=f'Row {i+1}')

plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''

### 选择合适的电压片段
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

lower_bound = 3
upper_bound = 3.5

valid_segments34 = find_valid_segments(voltage34, cycle_col='Cycle_Index', voltage_col='Voltage', lower_bound=lower_bound,
                                     upper_bound=upper_bound)
valid_segments42 = find_valid_segments(voltage42, cycle_col='Cycle_Index', voltage_col='Voltage', lower_bound=lower_bound,
                                     upper_bound=upper_bound)

cycles_data =valid_segments42
cycles_data5 =valid_segments34

### 三次样条曲线插值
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

data_array7 = soh42.values
data_array5= soh34.values
train_y=data_array7.reshape(-1, 1)
test_y=data_array5.reshape(-1, 1)


### 提取特征

n_inputs = 138
input_layer = Input(shape=(n_inputs,))

e1 = Dense(n_inputs/2, activation="relu")(input_layer)
e2 = Dense(n_inputs/4, activation="relu")(e1)
# 瓶颈层
encoded = Dense(30, activation="relu")(e2)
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


non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = encoded_test[:, non_zero_columns_indices5]


# 筛选特征，
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh42)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:5]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)


top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh34)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:5]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)



from sklearn.preprocessing import MinMaxScaler
scaler_1 = MinMaxScaler(feature_range=(0,1))


a7=scaler_1.fit_transform(a7)
a5=scaler_1.fit_transform(a5)


train_x =np.expand_dims(a7, axis=-1)
test_x = np.expand_dims(a5, axis=-1)


encoder_inputs = tf.keras.layers.Input(shape=(train_x.shape[1], train_x.shape[2]))
encoder_l1 = tf.keras.layers.LSTM(128, return_sequences=True, return_state=True)
encoder_outputs1 = encoder_l1(encoder_inputs)
encoder_states1 = encoder_outputs1[1:]
encoder_l2 = tf.keras.layers.LSTM(128, return_state=True)
encoder_outputs2 = encoder_l2(encoder_outputs1[0])
encoder_states2 = encoder_outputs2[1:]
#
decoder_inputs = tf.keras.layers.RepeatVector(train_x.shape[2])(encoder_outputs2[0])
#
decoder_l1 = tf.keras.layers.LSTM(128, return_sequences=True)(decoder_inputs, initial_state=encoder_states1)
decoder_l2 = tf.keras.layers.LSTM(128, return_sequences=True)(decoder_l1, initial_state=encoder_states2)
decoder_outputs2 = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(train_x.shape[2]))(decoder_l2)
#
model_e2d2 = tf.keras.models.Model(encoder_inputs, decoder_outputs2)
#
model_e2d2.summary()
reduce_lr = tf.keras.callbacks.LearningRateScheduler(lambda x: 1e-3 * 0.90 ** x)
model_e2d2.compile(optimizer=tf.keras.optimizers.Adam(), loss=tf.keras.losses.Huber())
history_e2d2 = model_e2d2.fit(train_x, train_y, epochs=100, validation_data=(test_x, test_y), batch_size=32,
                              callbacks=[reduce_lr], verbose=0)
yhat = model_e2d2.predict(test_x)
yhat = np.squeeze(yhat)

plt.plot(history_e2d2.history['loss'])
plt.plot(history_e2d2.history['val_loss'])
plt.xlabel('Epochs', fontsize=20)
plt.ylabel('Loss', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(yhat, '#EE2928', label='Prediction')
plt.plot(data_array5, '#A55BA4', label='Actual')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

rmse = np.sqrt(mean_squared_error(data_array5, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(data_array5, yhat)
print('Test MAE: %.3f' % mae)