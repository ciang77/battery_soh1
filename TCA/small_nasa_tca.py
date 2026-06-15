import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
from keras.models import Model
from keras.layers import Input, Dense, LSTM, Conv1D, Dropout, Bidirectional, Multiply
from keras.models import Model
from sklearn.neighbors import LocalOutlierFactor
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import os
import torch
import dgl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt
import dgl.function as fn
from sklearn.preprocessing import MinMaxScaler
import dgl
import torch.nn.functional as F
import networkx as nx
from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout
import torch.nn.init as init
import os
from random import seed
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam

from tensorflow.python.keras import Input
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from keras.models import Model
import matplotlib
from scipy.interpolate import interp1d
from scipy.interpolate import CubicSpline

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
B0026 = load_data('B0026')
B0027 = load_data('B0027')
B0028 = load_data('B0028')



selected_columns = [0, 2, 3, 4, 7]
hvt7 = B0007.iloc[:, selected_columns]
hvt5 = B0005.iloc[:, selected_columns]

hvt26 = B0026.iloc[:, selected_columns]
hvt27 = B0027.iloc[:, selected_columns]
hvt28 = B0028.iloc[:, selected_columns]



hvt7 = hvt7[(hvt7['cycle'] != 33) & (hvt7['cycle'] != 170) & (hvt7['cycle'] != 1)]
hvt5 = hvt5[(hvt5['cycle'] != 33) & (hvt5['cycle'] != 170) & (hvt7['cycle'] != 1)]

#这三个电池考虑是否剔除25个循环
hvt26 = hvt26[(hvt26['cycle'] != 31) & (hvt26['cycle'] !=25)& (hvt26['cycle'] !=9)]
hvt27 = hvt27[(hvt27['cycle'] != 31) & (hvt27['cycle'] !=25)& (hvt27['cycle'] !=9)]
hvt28 = hvt28[(hvt28['cycle'] != 31) & (hvt28['cycle'] !=25)& (hvt28['cycle'] !=9)]




hvt7 = hvt7[(hvt7['voltage_measured'] >= 3.9) & (hvt7['voltage_measured'] <= 4.15)]
hvt5 = hvt5[(hvt5['voltage_measured'] >= 3.9) & (hvt5['voltage_measured'] <= 4.15)]

hvt26 = hvt26[(hvt26['voltage_measured'] >= 3.9) & (hvt26['voltage_measured'] <= 4.15)]
hvt27 = hvt27[(hvt27['voltage_measured'] >= 3.9) & (hvt27['voltage_measured'] <= 4.15)]
hvt28 = hvt28[(hvt28['voltage_measured'] >= 3.9) & (hvt28['voltage_measured'] <= 4.15)]

selected_columns1 = [0, 1]
voltage7 = hvt7.iloc[:, selected_columns1]
voltage5 = hvt5.iloc[:, selected_columns1]

voltage26 = hvt26.iloc[:, selected_columns1]
voltage27 = hvt27.iloc[:, selected_columns1]
voltage28 = hvt28.iloc[:, selected_columns1]



grouped_data = voltage7.groupby('cycle')['voltage_measured']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage5.groupby('cycle')['voltage_measured']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]

grouped_data26 = voltage26.groupby('cycle')['voltage_measured']
cycles_data26 = [group.reset_index(drop=True) for _, group in grouped_data26]

grouped_data27 = voltage27.groupby('cycle')['voltage_measured']
cycles_data27 = [group.reset_index(drop=True) for _, group in grouped_data27]


grouped_data28 = voltage28.groupby('cycle')['voltage_measured']
cycles_data28 = [group.reset_index(drop=True) for _, group in grouped_data28]


#现在使用26,27,28三块电池
max_length = max(len(sublist) for sublist in cycles_data26)
'''
aligned_data = np.zeros((len(cycles_data), max_length))
for i, sublist in enumerate(cycles_data):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data5 = np.zeros((len(cycles_data5), max_length))
for i, sublist in enumerate(cycles_data5):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data5[i] = cs(np.linspace(0, len(sublist) - 1, max_length))
'''
aligned_data26 = np.zeros((len(cycles_data26), max_length))
for i, sublist in enumerate(cycles_data26):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data26[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data27 = np.zeros((len(cycles_data27), max_length))
for i, sublist in enumerate(cycles_data27):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data27[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data28 = np.zeros((len(cycles_data28), max_length))
for i, sublist in enumerate(cycles_data28):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data28[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

#feature = np.array(aligned_data)
#feature5 = np.array(aligned_data5)
feature26 = np.array(aligned_data26)
feature27 = np.array(aligned_data27)
feature28 = np.array(aligned_data28)
'''


plt.figure(figsize=(8, 6))
for i in range(len(feature26)):
    plt.plot(feature26[i], label=f'Row {i+1}')

plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i in range(len(feature27)):
    plt.plot(feature27[i], label=f'Row {i+1}')

plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i in range(len(feature28)):
    plt.plot(feature28[i], label=f'Row {i+1}')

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

soh26 = pd.read_csv('D:/desktop/AE/data/nasa26_soh.csv')
soh26 = soh26['capacity']
soh27 = pd.read_csv('D:/desktop/AE/data/nasa27_soh.csv')
soh27 = soh27['capacity']
soh28 = pd.read_csv('D:/desktop/AE/data/nasa28_soh.csv')
soh28 = soh28['capacity']



data_array7 = soh7.values
data_array5 = soh5.values
data_array26 = soh26.values
data_array27 = soh27.values
data_array28 = soh28.values

train_y = data_array26.reshape(-1, 1)
test_y = data_array27.reshape(-1, 1)

from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

from keras.models import Model
from keras.layers import Input, Dense
from keras.layers import Input, Conv1D, MaxPooling1D, UpSampling1D
from keras.models import Model

n_inputs = 912
input_layer = Input(shape=(n_inputs,))  # 定义输入维度

e1 = Dense(n_inputs / 4, activation="relu")(input_layer)
e2 = Dense(n_inputs / 8, activation="relu")(e1)
e3 = Dense(n_inputs / 16, activation="relu")(e2)
e4 = Dense(n_inputs / 32, activation="relu")(e3)

# 瓶颈层
encoded = Dense(26, activation="relu")(e4)

# decoder
d0 = Dense(n_inputs / 32, activation="sigmoid")(encoded)
d1 = Dense(n_inputs / 16, activation="sigmoid")(d0)
d2 = Dense(n_inputs / 8, activation="sigmoid")(d1)
decoded = Dense(n_inputs / 4, activation="sigmoid")(d2)
output = Dense(n_inputs, activation='linear')(decoded)

autoencoder = Model(input_layer, output)
encoder = Model(input_layer, encoded)
# autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])
# autoencoder.fit(feature, feature, validation_data=(feature5, feature5), epochs=20, batch_size=25, shuffle=True, verbose=2)


encoded_train = encoder.predict(feature26)
encoded_test = encoder.predict(feature27)


non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = encoded_test[:, non_zero_columns_indices5]

#  TCA模块
import numpy as np
from sklearn import metrics
import pandas as pd
import scipy.linalg
import sklearn.metrics
from sklearn.neighbors import KNeighborsClassifier

def mmd_linear(X, Y):
    """MMD using linear kernel (i.e., k(x,y) = <x,y>)
    Note that this is not the original linear MMD, only the reformulated and faster version.
    The original version is:
        def mmd_linear(X, Y):
            XX = np.dot(X, X.T)
            YY = np.dot(Y, Y.T)
            XY = np.dot(X, Y.T)
            return XX.mean() + YY.mean() - 2 * XY.mean()
    Arguments:
        X {[n_sample1, dim]} -- [X matrix]
        Y {[n_sample2, dim]} -- [Y matrix]
    Returns:
        [scalar] -- [MMD value]
    """
    delta = X.mean(0) - Y.mean(0)
    return delta.dot(delta.T)
def mmd_rbf(X, Y, gamma=1.0):

    XX = metrics.pairwise.rbf_kernel(X, X, gamma)
    YY = metrics.pairwise.rbf_kernel(Y, Y, gamma)
    XY = metrics.pairwise.rbf_kernel(X, Y, gamma)
    return XX.mean() + YY.mean() - 2 * XY.mean()
def mmd_poly(X, Y, degree=2, gamma=1, coef0=1):

    XX = metrics.pairwise.polynomial_kernel(X, X, degree, gamma, coef0)
    YY = metrics.pairwise.polynomial_kernel(Y, Y, degree, gamma, coef0)
    XY = metrics.pairwise.polynomial_kernel(X, Y, degree, gamma, coef0)
    return XX.mean() + YY.mean() - 2 * XY.mean()

class MMD():
    def __init__(self, kernel='linear', gamma=1, degree=2, coef=1):
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef = coef

    def mmd_dist(self, X, Y):
        if self.kernel == 'linear':
            return mmd_linear(X, Y)
        elif self.kernel == 'poly':
            return mmd_poly(X, Y, degree=self.degree, gamma=self.gamma, coef0=self.coef)
        elif self.kernel == 'rbf':
            return mmd_rbf(X, Y, gamma=self.gamma)
        else:
            raise AssertionError('Invalid kernel')

mmd_calculator = MMD(kernel='rbf')

def kernel(ker, X1, X2, degree=3, gamma=1, coef=1):
    K = None
    if not ker or ker == 'primal':
        K = X1
    elif ker == 'linear':
        # print(f'=== {ker} kernel ===')
        if X2 is not None:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T, np.asarray(X2).T)
        else:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T)
    elif ker == 'rbf':
        # print(f'=== {ker} kernel ===')
        if X2 is not None:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, np.asarray(X2).T, gamma)
        else:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, None, gamma)

    elif ker == 'poly':
        # print(f'=== {ker} kernel ===')
        if X2 is not None:
            K = sklearn.metrics.pairwise.polynomial_kernel(np.asarray(X1).T, np.asarray(X2).T, degree, gamma, coef)
        else:
            K = sklearn.metrics.pairwise.polynomial_kernel(np.asarray(X1).T, None, degree, gamma, coef)

    return K
class TCA:
    def __init__(self, kernel_type='primal', dim=30, lamb=1.0, gamma=1):
        self.kernel_type = kernel_type
        self.dim = dim
        self.lamb = lamb
        self.gamma = gamma


    def fit(self, Xs, Xt):
        X = np.hstack((Xs.T, Xt.T))
        X /= np.linalg.norm(X, axis=0)

        m, n = X.shape
        ns, nt = len(Xs), len(Xt)
        e = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))
        M = e * e.T
        M = M / np.linalg.norm(M, 'fro')
        H = np.eye(n) - 1 / n * np.ones((n, n))
        K = kernel(self.kernel_type, X, None, gamma=self.gamma)
        n_eye = m if self.kernel_type == 'primal' else n
        a, b = np.linalg.multi_dot([K, M, K.T]) + self.lamb * np.eye(n_eye), np.linalg.multi_dot([K, H, K.T])
        w, V = scipy.linalg.eig(a, b)
        ind = np.argsort(w)
        A = V[:, ind[:self.dim]]
        Z = np.dot(A.T, K)
        Z /= np.linalg.norm(Z, axis=0)

        Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T
        return Xs_new, Xt_new


# 筛选特征，
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh26)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)
# 获取相关系数最高的五列的索引
top7 = [index for index, _ in top7[:7]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top7], axis=1)


top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh27)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)
# 获取相关系数最高的五列的索引
top5 = [index for index, _ in top5[:7]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top5], axis=1)

'''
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

a55= outlier_fix(a5)
a77= outlier_fix(a7)


plt.figure(figsize=(8, 6))
plt.plot(a7[:, 0], 'r',  label='source_data')
plt.plot(a77[:, 0], 'g',  label='outlier_fix_data')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='upper right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(a7, 'r',  label='source_data')
plt.plot(a77, 'g',  label='outlier_fix_data')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='upper right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()
'''

from sklearn.preprocessing import MinMaxScaler
scaler_1 = MinMaxScaler(feature_range=(0,1))
scaler_2 = MinMaxScaler(feature_range=(0,1))

a7=scaler_1.fit_transform(a7)
a5=scaler_2.fit_transform(a5)


md=a7.shape[1]
non_zero_mmd_dims = []  # 存储非零 MMD 对应的维度
for dim in range(1, md):
    tca = TCA(kernel_type='rbf', dim=dim, lamb=0.001)
    Xs, Xt = tca.fit(a7, a5)
    mmd_value = mmd_calculator.mmd_dist(Xs, Xt)
    print("For dimension =", dim, ", MMD value:", mmd_value)
    if mmd_value != 0:
        non_zero_mmd_dims.append((mmd_value, dim))

# 按照非零 MMD 值排序
non_zero_mmd_dims.sort(key=lambda x: x[0])
best_dim = non_zero_mmd_dims[0][1]

tca1 = TCA(kernel_type='rbf', dim=best_dim, lamb=0.01)
train_x, test_x = tca1.fit(a7, a5)

'''
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
sns.kdeplot(a7[:, 0], label='AE_train', fill=True, color='r')
sns.kdeplot(a5[:, 0], label='AE_test', fill=True, color='g')
plt.ylabel('density', fontsize=20)
plt.xlabel('value', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.kdeplot(train_x[:, 0], label='AE_train', fill=True, color='r')
sns.kdeplot(test_x[:, 0], label='AE_test', fill=True, color='g')
plt.ylabel('density', fontsize=20)
plt.xlabel('value', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''

train_x =np.expand_dims(train_x, axis=-1)
test_x = np.expand_dims(test_x, axis=-1)


###
optimizer = Adam(lr=0.001)

model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=100, batch_size=16, validation_data=(test_x, test_y), verbose=1,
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

