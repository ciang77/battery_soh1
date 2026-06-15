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
df34 = pd.read_csv('D:/desktop/result/source/ch5.csv')
df42 = pd.read_csv('D:/desktop/result/source/ch28.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 786)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1146)]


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


plt.figure(figsize=(8, 6))
for i in range(len(feature5)):
    plt.plot(feature5[i], label=f'Row {i+1}')

plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

'''
### 选择合适的电压片段,42训练集，5测试集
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

lower_bound = 2.6
upper_bound = 3.6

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
'''
plt.figure(figsize=(8, 6))
plt.plot(data_array5, '#EE2928', label='test')
plt.plot(data_array7, '#A55BA4', label='train')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''
### 提取特征

n_inputs = 93
input_layer = Input(shape=(n_inputs,))

e1 = Dense(n_inputs/2, activation="relu")(input_layer)
# 瓶颈层
encoded = Dense(40, activation="relu")(e1)
# decoder
d0 = Dense(n_inputs/2, activation="sigmoid")(encoded)
output = Dense(n_inputs, activation='linear')(d0)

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

top77 = [index for index, _ in top7[:6]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)


top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh34)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:6]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)

def outlier_fix(data):
    repaired_data = np.copy(data)

    # 对每一列进行异常点检测和修复
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOF 算法进行异常点检测
        lof = LocalOutlierFactor(n_neighbors=3)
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
'''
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
plt.plot(a5[:, 0], 'r',  label='test')
plt.plot(a55[:, 0], 'g',  label='test')
plt.plot(a555[:, 0], 'k',  label='test')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''
#TCA模块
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

a7=scaler_1.fit_transform(a777)
a5=scaler_1.fit_transform(a555)
'''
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
'''
#tca1 = TCA(kernel_type='rbf', dim=2, lamb=0.001)
#train_x, test_x = tca1.fit(a7, a5)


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

train_x =np.expand_dims(a7, axis=-1)
test_x = np.expand_dims(a5, axis=-1)


###


model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
reduce_lr = tf.keras.callbacks.LearningRateScheduler(lambda x: 1e-3 * 0.90 ** x)
model.compile(optimizer=tf.keras.optimizers.Adam(), loss=tf.keras.losses.Huber())
history = model.fit(train_x, train_y, epochs=50, batch_size=24, validation_data=(test_x, test_y), callbacks=[reduce_lr],verbose=1,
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
