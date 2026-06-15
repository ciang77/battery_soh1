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
    def __init__(self, kernel_type='primal', dim=30, lamb=1, gamma=1):
        self.kernel_type = kernel_type
        self.dim = dim
        self.lamb = lamb
        self.gamma = gamma

    def fit(self, Xs, Xt):
        X = np.hstack((Xs.T, Xt.T))
        X /= np.linalg.norm(X, axis=0)
        # count = 0
        # for i in range(0, len(X)):
        #     for j in range(0, len(X[0])):
        #         count = count + 1
        #         if (math.isnan(X[i][j])):
        #             X[i][j] = 0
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

# load data
a77 = pd.read_csv('D:/desktop/data7.csv', header=None)
a55 = pd.read_csv('D:/desktop/data5.csv', header=None)

soh7 = pd.read_csv('D:/desktop/AE/data/nasa7_soh.csv')
soh7 = soh7['capacity']

soh5 = pd.read_csv('D:/desktop/AE/data/nasa5_soh.csv')
soh5 = soh5['capacity']

data_array7 = soh7.values
data_array5 = soh5.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)

# 归一化
from sklearn.preprocessing import MinMaxScaler
scaler_1 = MinMaxScaler(feature_range=(0,1))
scaler_2 = MinMaxScaler(feature_range=(0,1))

a7 = scaler_1.fit_transform(a77)
a5= scaler_2.fit_transform(a55)



tca = TCA(kernel_type='linear', dim=2, lamb=0.01)
train_x, test_x = tca.fit(a7, a5)

import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt

'''
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))
# 画第一个子图（包含两个变量的第一列）
sns.kdeplot(train_x[:, 0], label='1_train', fill=True, color='r', ax=axes[0])
sns.kdeplot(test_x[:, 0], label='1_test', fill=True, color='g', ax=axes[0])
axes[0].set_xlabel('Feature Value', fontsize=20)
axes[0].set_ylabel('Density', fontsize=20)
axes[0].tick_params(axis='both', which='major', labelsize=16)
axes[0].legend(loc='upper left', fontsize=14, framealpha=0, handlelength=1, handleheight=1)

# 画第二个子图（包含两个变量的第二列）
sns.kdeplot(train_x[:, 1], label='2_train', fill=True, color='b', ax=axes[1])
sns.kdeplot(test_x[:, 1], label='2_test', fill=True, color='k', ax=axes[1])
axes[1].set_xlabel('Feature Value', fontsize=20)
axes[1].set_ylabel('Density', fontsize=20)
axes[1].tick_params(axis='both', which='major', labelsize=16)
axes[1].legend(loc='upper left', fontsize=14, framealpha=0, handlelength=1, handleheight=1)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(train_x[:, 0], '#EE2928', label='train')
plt.plot(test_x[:, 0], '#A55BA4', label='test')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(train_x[:,1], '#EE2928', label='train')
plt.plot(test_x[:, 1], '#A55BA4', label='test')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''
from sklearn.neighbors import LocalOutlierFactor
from scipy.interpolate import CubicSpline

'''
def min_max_normalize(data):
    # 找到每列的最小值和最大值
    min_vals = np.min(data, axis=0)
    max_vals = np.max(data, axis=0)

    # 应用归一化公式
    normalized_data = (data - min_vals) / (max_vals - min_vals)

    return normalized_data

normalized_data = min_max_normalize(train_x)
normalized_data1 = min_max_normalize(test_x)
print("Normalized Data:\n", normalized_data)


fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 6))
# 画第一个子图（包含两个变量的第一列）
sns.kdeplot(normalized_data[:, 0], label='1_train', fill=True, color='r', ax=axes[0])
sns.kdeplot(normalized_data1[:, 0], label='1_test', fill=True, color='g', ax=axes[0])
axes[0].set_xlabel('Feature Value', fontsize=20)
axes[0].set_ylabel('Density', fontsize=20)
axes[0].tick_params(axis='both', which='major', labelsize=16)
axes[0].legend(loc='upper left', fontsize=14, framealpha=0, handlelength=1, handleheight=1)

# 画第二个子图（包含两个变量的第二列）
sns.kdeplot(normalized_data[:, 1], label='2_train', fill=True, color='b', ax=axes[1])
sns.kdeplot(normalized_data1[:, 1], label='2_test', fill=True, color='k', ax=axes[1])
axes[1].set_xlabel('Feature Value', fontsize=20)
axes[1].set_ylabel('Density', fontsize=20)
axes[1].tick_params(axis='both', which='major', labelsize=16)
axes[1].legend(loc='upper left', fontsize=14, framealpha=0, handlelength=1, handleheight=1)
plt.tight_layout()
plt.show()
'''

train_x =np.expand_dims(train_x, axis=-1)
test_x = np.expand_dims(test_x, axis=-1)


from tensorflow.keras.optimizers import Adam
import torch.optim as optim
import networkx as nx
from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout


optimizer = Adam(lr=0.003)
model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=50, batch_size=16, validation_data=(test_x, test_y), verbose=1,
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
