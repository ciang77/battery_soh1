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

charge34 = df34[(df34['Charge_Capacity']<= 1.05001)&(df34['Discharge_Capacity']<= 0.00001)]
charge42 = df42[(df42['Charge_Capacity']<= 1.05001)&(df42['Discharge_Capacity']<= 0.00001)]

selected_columns = [0,1,5,6,7]
t34=charge34.iloc[:, selected_columns]
t42=charge42.iloc[:, selected_columns]

selected_columns1 = [2,4]
voltage34=t34.iloc[:,selected_columns1]
voltage42=t42.iloc[:,selected_columns1]

grouped_data = voltage42.groupby('Cycle_Index')['Voltage']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]
longest_sublist = max(cycles_data, key=len)

import numpy as np
from scipy.interpolate import interp1d

longest_length = max(len(sublist) for sublist in cycles_data)
longest_length1, longest_index = max((len(sublist), i) for i, sublist in enumerate(cycles_data))

# Print the longest sublist's length and index
print("Longest sublist length:", longest_length1)
print("Longest sublist index:", longest_index)

x_values = np.arange(longest_length)

interpolated_data = []
for sublist in cycles_data:
    interp_func = interp1d(np.arange(len(sublist)), sublist, kind='linear', fill_value="extrapolate")
    interpolated_sublist = interp_func(np.linspace(0, len(sublist) - 1, longest_length))
    interpolated_data.append(interpolated_sublist)


'''
sublists = cycles_data[:5]
plt.figure(figsize=(8, 6))

for i, sublist in enumerate(sublists, start=1):
    plt.plot(sublist, label=f'Sublist {i}')
plt.xlabel('Sample point', fontsize = 20)
plt.ylabel('Voltage', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.grid(True)
plt.show()


sublists1 = interpolated_data[:5]
plt.figure(figsize=(8, 6))
for i, sublist1 in enumerate(sublists1, start=1):
    plt.plot(sublist1, label=f'Sublist {i}')
plt.xlabel('Sample point', fontsize = 20)
plt.ylabel('Voltage', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.grid(True)
plt.show()
'''
feature = np.array(interpolated_data)
'''
cycle600 = feature[599]
cycle700 = feature[699]
cycle800 = feature[799]
cycle1000 = feature[999]

plt.figure(figsize=(8, 6))
plt.plot(cycle600, '#6DBD44',label='cycle 600')
plt.plot(cycle700,'#64C9D4', label='cycle 700')
plt.plot(cycle800, '#EE2928',label='cycle 800')
plt.plot(cycle1000, '#A55BA4',label='cycle 1000')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''
train_split_index = int(0.7 * len(feature))
train_x = feature[:train_split_index]
#train_x=train_x.reshape(-1, 1)

test_x =feature[train_split_index:]
#test_x=test_x.reshape(-1, 1)

data_array = soh42.values
train_split = int(0.7 * len(data_array))

train_y = data_array[:train_split]
train_y=train_y.reshape(-1, 1)
test_y = data_array[train_split:]
test_y=test_y.reshape(-1, 1)

def cnn_model(dr1, dense1, look_back):
    inputs = Input(shape=(look_back, INPUT_DIMS)) #输入层
    x = Conv1D(filters=8, kernel_size=1, activation='relu')(inputs)  # , padding = 'same'  #卷积层
    x = Dropout(dr1)(x)         #droupout层
    x = Flatten()(x)                #数据一维化
    output = Dense(dense1)(x)           #输出层
    output = Dense(pre_year, activation='linear')(output)
    model = Model(inputs=[inputs], outputs=output)
    return model

def fit_size(x, y):
    from sklearn import preprocessing
    x_MinMax = preprocessing.MinMaxScaler()
    y_MinMax = preprocessing.MinMaxScaler()
    x = x_MinMax.fit_transform(x)
    y = y_MinMax.fit_transform(y)
    return x, y, y_MinMax

# 定义平铺函数
def flatten(X):
    flattened_X = np.empty((X.shape[0], X.shape[2]))
    for i in range(X.shape[0]):
        flattened_X[i] = X[i, (X.shape[1] - 1), :]
    return (flattened_X)

INPUT_DIMS = train_x.shape[1]

pre_year = 1


parameters =  {'lr': 0.002329824328245974, 'batch_size': 4, 'dense1': 85, 'dr1': 0.5777687768322071, 'epochs': 31, 'look_back': 2}

lr = parameters['lr']
dr1 = parameters['dr1']
look_back = parameters['look_back']
batch_size = parameters['batch_size']
dense1 = parameters['dense1']
epochs = parameters['epochs']




m = cnn_model(dr1, dense1, look_back)
optimizer = Adam(lr)
m.compile(loss='mae', optimizer=optimizer)
hist = m.fit(train_x, train_y, epochs=epochs, batch_size=batch_size)

pred_y = m.predict(test_x)
mae = mean_absolute_error(test_y, pred_y)
rmse = mean_squared_error(test_y, pred_y)** 0.5
print("MAE = {} ".format(mae))
print("RMSE = {}".format(rmse))

plt.plot(pred_y, label='Actual SoH', color='r')
plt.plot(test_y,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.axhline(y=0.8, linestyle='--', color='k', label='age ending')
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()