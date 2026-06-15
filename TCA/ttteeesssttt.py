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
soh7 = pd.read_csv('D:/desktop/AE/data/nasa7_soh.csv')
soh7 = soh7['capacity']
soh5 = pd.read_csv('D:/desktop/AE/data/nasa5_soh.csv')
soh5 = soh5['capacity']

data_array7 = soh7.values
data_array5 = soh5.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)


a7 = pd.read_csv('D:/desktop/B0007_encode.csv')
a5 = pd.read_csv('D:/desktop/B0005_encode.csv')

a7=a7.to_numpy()
a5=a5.to_numpy()

# 筛选特征，
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh7)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:20]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)


top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh5)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:20]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)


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


from sklearn.preprocessing import MinMaxScaler
scaler_1 = MinMaxScaler(feature_range=(0,1))

a7=scaler_1.fit_transform(a7)
a5=scaler_1.fit_transform(a5)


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

tca1 = TCA(kernel_type='rbf', dim=best_dim, lamb=0.001)
train_x, test_x = tca1.fit(a7, a5)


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


