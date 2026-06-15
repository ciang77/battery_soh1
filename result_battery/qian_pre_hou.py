import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.metrics import r2_score
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers, Model
from sklearn.preprocessing import MinMaxScaler
from matplotlib.font_manager import FontProperties
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K

from keras.layers import Input, Dense, LSTM,Conv1D,Dropout,Bidirectional,Multiply
from keras.models import Model

from keras.layers import Multiply
from keras.layers.core import *

from keras.models import *
from sklearn.preprocessing import MinMaxScaler
# ===============================================读取训练集和测试集数据===========================================================

# 读取 soh 文件
soh_data = pd.read_csv(r'D:\desktop\nasa7_soh.csv')
dyj = pd.read_csv(r'D:\desktop\dyj7.csv')

array_percent = dyj.values
data_length = len(dyj)
split_index = int(0.7 * data_length)

data_70_percent = dyj.iloc[:split_index, :]
data_30_percent = dyj.iloc[split_index:, :]
array_70_percent = data_70_percent.values
array_30_percent = data_30_percent.values

data_70_percent1 = soh_data.iloc[:split_index, :]
data_30_percent1 = soh_data.iloc[split_index:, :]
array_70_percent1 = data_70_percent1.values
array_30_percent1 = data_30_percent1.values

X_train=data_70_percent
X_test=data_30_percent

y_train=data_70_percent1
y_test=data_30_percent1

# 调整输入数据形状（samples, time steps, features）
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1]))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1]))
y_train=np.reshape(y_train, (y_train.shape[0], y_train.shape[1]))

def build_model():
    model = Sequential()
    model.add(LSTM(60, activation='softsign', input_shape=(X_train.shape[1], 1)))
    model.add(Dense(1, activation='linear'))
    model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))
    return model


model = build_model()
model.fit(X_train, y_train, epochs=200, batch_size=8, verbose=1)
prediction_test = model.predict(X_test)



'''
from tensorflow.keras.optimizers import Adam
input_shape = (2, 1)
optimizer = Adam(learning_rate=0.001)

loss_function = 'mse'
epochs = 200
batch_size =8

model = Sequential()
model.add(LSTM(16, activation='softsign',input_shape=(X_train.shape[1], 1)))
model.add(Dense(1, activation='linear'))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1, shuffle=False)
prediction_test = model.predict(X_test)
'''

# 评价指标
rmse_test = np.sqrt(mean_squared_error(y_test, prediction_test))
mae_test = mean_absolute_error(y_test, prediction_test)
score_test = r2_score(y_test, prediction_test)
print("测试集:")
print('RMSE: ', rmse_test)
print('MAE: ', mae_test)
print('Score: ', score_test)

line_1, = plt.plot(y_train, color='k', label='real_')
line_2, = plt.plot(np.arange(len(y_train), len(y_train) + len(y_test)),y_test, color='r', label='_real')
start_x_prediction_test = len(y_train)
end_x_prediction_test = start_x_prediction_test + len(prediction_test)
line_3, = plt.plot(np.arange(start_x_prediction_test, end_x_prediction_test), prediction_test, color='g', label='pre')
plt.xlabel('Discharge cycle', fontsize=22, fontname='Times New Roman')
plt.ylabel('SOH', fontsize=22, fontname='Times New Roman')
plt.legend(loc='upper right')
plt.show()

from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from bayes_opt import BayesianOptimization
from keras.models import Sequential
from keras.layers import Conv1D, LSTM, Dense
import numpy as np


# 定义目标函数
def target_function(learning_rate, batch_size):
    # 将超参数转换为适当的类型
    optimizer = Adam(learning_rate=float(learning_rate))

    batch_size=int(batch_size)
    # 构建模型
    model = Sequential()
    model.add(LSTM(16, activation='softsign', input_shape=(X_train.shape[1], 1)))
    model.add(Dense(1, activation='linear'))
    model.compile(loss='mse', optimizer=optimizer)
    model.fit(X_train, y_train, epochs=200, batch_size=batch_size, verbose=1, shuffle=False)
    prediction_test = model.predict(X_test)

    mse=mean_squared_error(y_test,prediction_test)

    # 返回负的验证集损失，因为贝叶斯优化器寻找最大值
    return -mse

# 指定超参数的搜索范围
pbounds = {'learning_rate': (0.001, 0.1),
           'batch_size': (8, 32)}

# 创建贝叶斯优化器
optimizer = BayesianOptimization(
    f=target_function,
    pbounds=pbounds,
    random_state=42,
)

# 开始优化
optimizer.maximize(init_points=3, n_iter=10)
# 获取最佳超参数
best_params = optimizer.max['params']
print("Best:", best_params)
