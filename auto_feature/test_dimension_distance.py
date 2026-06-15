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
import math
import numpy as np
import scipy.io
import scipy.linalg
import sklearn.metrics
from pandas import read_csv
from sklearn.preprocessing import MinMaxScaler
import pandas as pd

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
    plt.plot(feature[i], label=f'Row {i + 1}')

plt.ylabel('Voltage', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i in range(len(feature5)):
    plt.plot(feature5[i], label=f'Row {i + 1}')

plt.ylabel('Voltage', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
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

e1 = Dense(n_inputs // 2, activation="relu")(input_layer)
e2 = Dense(n_inputs // 4, activation="relu")(e1)
e3 = Dense(n_inputs // 8, activation="relu")(e2)
e4 = Dense(n_inputs // 16, activation="relu")(e3)

# 瓶颈层
encoded = Dense(40, activation="relu")(e4)

# decoder
d0 = Dense(n_inputs //16, activation="sigmoid")(encoded)
d1 = Dense(n_inputs // 8, activation="sigmoid")(d0)
d2 = Dense(n_inputs // 4, activation="sigmoid")(d1)
decoded = Dense(n_inputs // 2, activation="sigmoid")(d2)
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

#np.savetxt('D:/desktop/data5.csv', a5, delimiter=',')
#np.savetxt('D:/desktop/data7.csv', a7, delimiter=',')

from sklearn.gaussian_process.kernels import  RBF
class TCA():
    def __init__(self, dim=30, lamda=1, gamma=1):
        '''
        :param dim: data dimension after projection
        :param lamb: lambda value, Lagrange multiplier
        :param gamma: length scale for rbf kernel
        '''
        self.dim = dim
        self.lamda = lamda
        self.kernel = 0.5*RBF(gamma,"fixed")

    def fit(self, Xs, Xt, ):
        '''
        :param Xs: ns * m_feature, source domain data
        :param Xt: nt * m_feature, target domain data
        Projecting Xs and Xt to a lower dimension by TCA
        source/target domain data expressed in a mapping space
        :return: Xs_new and Xt_new
        '''
        # formular in paper Domain Adaptation via Transfer Component Analysis
        # Eq.(2)
        X = np.vstack((Xs, Xt))
        K = self.kernel(X)
        # cal matrix L
        ns, nt = len(Xs), len(Xt)
        if self.dim > (ns + nt):
            raise DimensionError('The maximum number of dimensions should be smaller than', (ns + nt))
        else:pass
        e = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))
        L = e * e.T
        # cal centering matrix H page 202 the last pargraph at left side
        n, _ = X.shape
        H = np.eye(n) - 1 / n * np.ones((n, n))
        # page 202 the last pargraph at right side
        matrix = np.linalg.inv(K @ L @ K + self.lamda * np.eye(n)) @ K @ H @ K
        # cal eigenvalues : w, eigenvectors :V
        w, V = scipy.linalg.eig(matrix)
        w, V = w.real, V.real
        # peak out the first self.dim components
        ind = np.argsort(abs(w))[::-1]
        A = V[:, ind[:self.dim]]
        # output the mapped data
        Z = K @ A
        Xs_new, Xt_new = Z[:ns, :], Z[ns:, :]
        return Xs_new, Xt_new
class DimensionError(Exception):
    pass


from sklearn.metrics import pairwise_distances
import numpy as np
from sklearn.metrics.pairwise import pairwise_kernels

def compute_mmd(Xs, Xt, dim, gamma):
    # 使用RBF核计算源域数据和目标域数据的映射后的特征
    Kss = pairwise_kernels(Xs, Xs, metric='rbf', gamma=gamma)
    Ktt = pairwise_kernels(Xt, Xt, metric='rbf', gamma=gamma)
    Kst = pairwise_kernels(Xs, Xt, metric='rbf', gamma=gamma)

    # 对Kss和Ktt做特征分解
    _, V_s = np.linalg.eigh(Kss)
    _, V_t = np.linalg.eigh(Ktt)

    # 选取特征向量中的前dim个作为映射后的特征空间
    V_s = V_s[:, -dim:]
    V_t = V_t[:, -dim:]

    # 计算MMD距离
    MMD = np.sum(np.dot(V_s.T, V_s)) / len(Xs) + np.sum(np.dot(V_t.T, V_t)) / len(Xt) - 2 * np.sum(
        np.dot(V_s.T, Kst).dot(V_t)) / len(Xs)

    return MMD

def find_min_mmd_distance(Xs, Xt, dim_range, gamma):
    min_distance = float('inf')
    best_dim = None
    best_Xs_new = None
    best_Xt_new = None

    for dim in dim_range:
        # 计算当前维度下的MMD距离
        MMD = compute_mmd(Xs, Xt, dim, gamma)

        # 更新最小距离和对应的维度以及映射后的数据
        if MMD < min_distance:
            min_distance = MMD
            best_dim = dim
            model = TCA(dim=dim, lamda=1, gamma=gamma)
            Train_X = np.vstack((Xs, Xt))
            Xs_new, Xt_new = model.fit(Train_X, Xs)
            best_Xs_new = Xs_new
            best_Xt_new = Xt_new

    return best_dim, min_distance, best_Xs_new, best_Xt_new


import numpy as np
from sklearn import metrics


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
    """MMD using rbf (gaussian) kernel (i.e., k(x,y) = exp(-gamma * ||x-y||^2 / 2))
    Arguments:
        X {[n_sample1, dim]} -- [X matrix]
        Y {[n_sample2, dim]} -- [Y matrix]
    Keyword Arguments:
        gamma {float} -- [kernel parameter] (default: {1.0})
    Returns:
        [scalar] -- [MMD value]
    """
    XX = metrics.pairwise.rbf_kernel(X, X, gamma)
    YY = metrics.pairwise.rbf_kernel(Y, Y, gamma)
    XY = metrics.pairwise.rbf_kernel(X, Y, gamma)
    return XX.mean() + YY.mean() - 2 * XY.mean()
def mmd_poly(X, Y, degree=2, gamma=1, coef0=1):
    # print('mmd: poly')
    """MMD using polynomial kernel (i.e., k(x,y) = (gamma <X, Y> + coef0)^degree)
    Arguments:a
        X {[n_sample1, dim]} -- [X matrix]
        Y {[n_sample2, dim]} -- [Y matrix]
    Keyword Arguments:
        degree {int} -- [degree] (default: {2})
        gamma {int} -- [gamma] (default: {1})
        coef0 {int} -- [constant item] (default: {0})
    Returns:
        [scalar] -- [MMD value]
    """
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


dim_range = range(1, 15)
gamma = 1

best_dim, min_distance, best_Xs_new, best_Xt_new = find_min_mmd_distance(a7, a5, dim_range, gamma)

print("Best dimension with minimum MMD distance:", best_dim)
print("Minimum MMD distance:", min_distance)