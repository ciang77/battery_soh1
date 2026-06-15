import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
import tensorflow as tf


from keras.layers import Input, Dense, LSTM,Conv1D,Dropout,Bidirectional,Multiply
from keras.models import Model
from keras.layers import concatenate
from keras.layers import Multiply
from keras.layers.core import *
from keras.layers import LSTM
from keras.models import *
import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family'] = 'Times New Roman'
dir_path1 = r'D:/PyCharm/code/py_project/CALCE/CS2_35.csv'  # CSV 文件路径
dir_path2 = r'D:/PyCharm/code/py_project/CALCE/CS2_36.csv'
dir_path3 = r'D:/PyCharm/code/py_project/CALCE/CS2_37.csv'
dir_path4 = r'D:/PyCharm/code/py_project/CALCE/CS2_38.csv'

df1 = pd.read_csv(dir_path1)
df2 = pd.read_csv(dir_path2)
df3 = pd.read_csv(dir_path3)
df4 = pd.read_csv(dir_path4)

soh1=df1["SoH"]
soh2=df2["SoH"]
soh3=df3["SoH"]
soh4=df4["SoH"]


target_labels1 = df1.iloc[:, 2]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)

target_labels2 = df2.iloc[:, 2]
first_element2 = target_labels2.iloc[0]
pre_soh2 = (target_labels2 / first_element2)

target_labels3 = df3.iloc[:, 2]
first_element3 = target_labels3.iloc[0]
pre_soh3 = (target_labels3 / first_element3)

target_labels4 = df4.iloc[:, 2]
first_element4 = target_labels4.iloc[0]
pre_soh4 = (target_labels4 / first_element4)





ccct1=df1["CCCT"]
ccct2=df2["CCCT"]
ccct3=df3["CCCT"]
ccct4=df4["CCCT"]



from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# 假设 ccct1 是一个 Series
scaler.fit(ccct1.values.reshape(-1, 1))   # 变成二维
ccct1 = scaler.transform(ccct1.values.reshape(-1, 1))

scaler.fit(ccct2.values.reshape(-1, 1))   # 变成二维
ccct2 = scaler.transform(ccct2.values.reshape(-1, 1))

scaler.fit(ccct3.values.reshape(-1, 1))   # 变成二维
ccct3 = scaler.transform(ccct3.values.reshape(-1, 1))

scaler.fit(ccct4.values.reshape(-1, 1))   # 变成二维
ccct4 = scaler.transform(ccct4.values.reshape(-1, 1))

# >=是前百分之多少，<=是后百分之多少
# 0.3是百分之七十，依次类推
# 训练37
X2 =ccct3
Y2=pre_soh3
# 测试集
X1 = ccct1[:253]
X11 = ccct1[253:]

Y1 =pre_soh1[:253]
Y11 =pre_soh1[253:]

# Y1.to_csv('D:/desktop/cs35-0.3.csv', index=False)
# Y11.to_csv('D:/desktop/cs35-0.7.csv', index=False)



import numpy as np

def create_dataset(series, timesteps=10):
    X, y = [], []
    for i in range(len(series) - timesteps):
        X.append(series[i:i+timesteps])
        y.append(series[i+timesteps])
    return np.array(X), np.array(y)

# ========== 训练集 ==========
timesteps = 10
train_data = X2.flatten()   # (N,)
train_Y = pre_soh3.to_numpy().flatten()

train_X, train_Y_array = create_dataset(train_data, timesteps)
train_Y_array = train_Y[timesteps:]  # 对齐 Y
train_X = train_X.reshape(train_X.shape[0], timesteps, 1)  # (样本数, 10, 1)
train_Y_array = train_Y_array.reshape(-1, 1)

# ========== 测试集 ==========
test_data = X11.flatten()
test_Y = Y11.to_numpy().flatten()

test_X, test_Y_array = create_dataset(test_data, timesteps)
test_Y_array = test_Y[timesteps:]
test_X = test_X.reshape(test_X.shape[0], timesteps, 1)
test_Y_array = test_Y_array.reshape(-1, 1)

print("train_X:", train_X.shape, "train_Y:", train_Y_array.shape)
print("test_X:", test_X.shape, "test_Y:", test_Y_array.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, LSTM, Dense, Dropout

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

input_shape = (timesteps, 1)

model = Sequential()
model.add(Conv1D(64, kernel_size=3, activation='relu', padding='causal', input_shape=input_shape))
model.add(MaxPooling1D(pool_size=2))
model.add(Dropout(0.3))

model.add(Conv1D(128, kernel_size=3, activation='relu', padding='causal'))
model.add(Dropout(0.3))

model.add(LSTM(64, return_sequences=True))
model.add(LSTM(32))
model.add(Dropout(0.3))

model.add(Dense(32, activation='relu'))
model.add(Dense(1))

optimizer = Adam(learning_rate=1e-3)  # 显式加学习率
model.compile(loss='mae', optimizer=optimizer)

history = model.fit(
    train_X, train_Y_array,
    epochs=100,
    batch_size=16,
    validation_data=(test_X, test_Y_array),
    verbose=1,
    shuffle=False
)


yhat = model.predict(test_X)



plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epochs')
plt.legend(loc='upper right')
plt.show()


plt.plot(test_Y_array, label='Actual SoH', color='r')
plt.plot(yhat,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()


from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(test_Y_array, yhat))
print('Test RMSE: %.6f' % rmse)
mae = mean_absolute_error(test_Y_array,yhat)
print('Test MAE: %.6f' % mae)
