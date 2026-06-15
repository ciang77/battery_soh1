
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
from sklearn.preprocessing import MinMaxScaler
plt.rcParams['font.family'] = 'Times New Roman'

df34 = pd.read_csv('D:/desktop/ch34.csv')

df5 = pd.read_csv('D:/desktop/ch5.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]

df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]



result34 = df34.groupby('Cycle_Index').last().reset_index()

result5 = df5.groupby('Cycle_Index').last().reset_index()

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)


capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)


# 等压降时间
discharge5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]

discharge34 = df34[(df34['Discharge_Capacity'] >= 0.0001)]

v34 = discharge34[(discharge34['Voltage'] > 2.3999) & (discharge34['Voltage'] < 3.520)]

v5 = discharge5[(discharge5['Voltage'] > 2.3999) & (discharge5['Voltage'] < 3.520)]

first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 2]

first_v34 = v34.groupby('Cycle_Index').first().reset_index()
first_vt34 = first_v34.iloc[:, 2]

last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 2]

last_v34 = v34.groupby('Cycle_Index').last().reset_index()
last_vt34 = last_v34.iloc[:, 2]



dyj34 = last_vt34 - first_vt34

dyj5 = last_vt5 - first_vt5

import statsmodels.api as sm

ldyj5 = sm.nonparametric.lowess(dyj5.values, dyj5.index.values, frac=0.2)
sdyj5= pd.DataFrame(ldyj5, index=dyj5.index, columns=['Index', 'Smoothed'])
dyj5=sdyj5.iloc[:, 1]


ldyj34 = sm.nonparametric.lowess(dyj34.values, dyj34.index.values, frac=0.2)
sdyj34 = pd.DataFrame(ldyj34, index=dyj34.index, columns=['Index', 'Smoothed'])
dyj34=sdyj34.iloc[:, 1]
# 等压升时间

charge5 = df5[(df5['Charge_Capacity']<= 1.03401)]

charge34 = df34[(df34['Charge_Capacity']<= 1.03401)]


vc5 = charge5[(charge5['Voltage'] > 2.49999) & (charge5['Voltage'] < 3.31999) & (charge5['Charge_Capacity'] < 0.8)]

vc34 = charge34[(charge34['Voltage'] > 2.4999) & (charge34['Voltage'] < 3.31999) & (charge34['Charge_Capacity'] < 0.8)]


first_vc5=vc5.groupby('Cycle_Index').first().reset_index()
first_vct5=first_vc5.iloc[:, 2]



first_vc34=vc34.groupby('Cycle_Index').first().reset_index()
first_vct34=first_vc34.iloc[:, 2]

last_vc5=vc5.groupby('Cycle_Index').last().reset_index()
last_vct5=last_vc5.iloc[:, 2]


last_vc34=vc34.groupby('Cycle_Index').last().reset_index()
last_vct34=last_vc34.iloc[:, 2]



dys34=last_vct34-first_vct34

dys5=last_vct5-first_vct5

ldys5 = sm.nonparametric.lowess(dys5.values, dys5.index.values, frac=0.2)
sdys5= pd.DataFrame(ldys5, index=dys5.index, columns=['Index', 'Smoothed'])
dys5=sdys5.iloc[:, 1]


ldys34 = sm.nonparametric.lowess(dys34.values, dys34.index.values, frac=0.2)
sdys34 = pd.DataFrame(ldys34, index=dys34.index, columns=['Index', 'Smoothed'])
dys34=sdys34.iloc[:, 1]



zu5 = pd.concat([dys5, dyj5], axis=1)
zu34 = pd.concat([dys34, dyj34], axis=1)


scaler = MinMaxScaler()
# 使用 fit_transform 对所有列进行归一化
norm5 = pd.DataFrame(scaler.fit_transform(zu5), columns=zu5.columns)
norm34 = pd.DataFrame(scaler.fit_transform(zu34), columns=zu34.columns)

train_Y=soh34
train_Y_array = train_Y.values
train_Y_array = train_Y_array.reshape((train_Y_array.shape[0], 1))

test_Y=soh5
test_Y_array = test_Y.values
test_Y_array = test_Y_array.reshape((test_Y_array.shape[0], 1))

train_X=norm34
train_X= train_X.values[:, :, np.newaxis]

test_X=norm5
test_X = test_X.values[:, :, np.newaxis]


input_shape = (2,1)
model = Sequential()
model.add(Conv1D(64, kernel_size=1, strides=3, activation='relu', input_shape=input_shape))
model.add(LSTM(32))
model.add(Dense(1))
model.compile(loss='mae', optimizer='adam')
history = model.fit(train_X, train_Y_array, epochs=200, batch_size=32, validation_data=(test_X, test_Y_array), verbose=1, shuffle = False)

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epochs')
plt.legend(loc='upper right')
plt.show()
# 随着训练周期的增多，损失值的变化

import time
import numpy as np
start_time = time.time()

# 模型预测
yhat = model.predict(test_X, batch_size=1)  # batch_size=1 可以测单样本推理时间

# 记录推理结束时间
end_time = time.time()

# 计算总推理时间
total_inference_time = end_time - start_time  # 单位：秒

# 单样本推理时间
num_samples = test_X.shape[0]
time_per_sample = total_inference_time / num_samples  # 单位：秒


print(f"Total inference time: {total_inference_time:.6f}s")
print(f"Inference time per sample: {time_per_sample*1000:.6f} ms")  # 转


plt.plot(test_Y_array, label='Actual SoH', color='r')
plt.plot(yhat,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.axhline(y=0.8, linestyle='--', color='k', label='age ending')
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()



from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(test_Y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_Y, yhat)
print('Test MAE: %.3f' % mae)


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, GRU, Dense
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ========== 单次实验函数 ==========
def run_experiment_gru(train_X, train_Y, test_X, test_Y, epochs=200, batch_size=32):
    input_shape = (train_X.shape[1], train_X.shape[2])
    model = Sequential()
    model.add(Conv1D(64, kernel_size=1, strides=3, activation='relu', input_shape=input_shape))
    model.add(GRU(32))  # LSTM 换成 GRU
    model.add(Dense(1))
    model.compile(loss='mae', optimizer='adam')

    start_time = time.time()
    history = model.fit(train_X, train_Y, epochs=epochs, batch_size=batch_size,
                        validation_data=(test_X, test_Y),
                        verbose=0, shuffle=False)
    end_time = time.time()

    # 预测
    yhat = model.predict(test_X, verbose=0)

    # 计算指标
    rmse = np.sqrt(mean_squared_error(test_Y, yhat))
    mae = mean_absolute_error(test_Y, yhat)
    runtime = end_time - start_time

    return rmse, mae, runtime, history, yhat

# ========== 多次实验，统计结果 ==========
num_runs = 10
rmse_list, mae_list, runtime_list = [], [], []

for i in range(num_runs):
    rmse, mae, runtime, history, yhat = run_experiment_gru(train_X, train_Y_array, test_X, test_Y_array)
    rmse_list.append(rmse)
    mae_list.append(mae)
    runtime_list.append(runtime)
    print(f"Run {i+1}: RMSE={rmse:.3f}, MAE={mae:.3f}, Time={runtime:.2f}s")

print("\n=== 统计结果 ===")
print(f"平均 RMSE: {np.mean(rmse_list):.4f}, 标准差: {np.std(rmse_list):.4f}")
print(f"平均 MAE: {np.mean(mae_list):.4f}, 标准差: {np.std(mae_list):.4f}")
print(f"平均训练时间: {np.mean(runtime_list):.2f}s, 标准差: {np.std(runtime_list):.2f}s")

# ========== 最后一次实验的曲线可视化 ==========
plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('Model Loss Curve (Conv1D + GRU)')
plt.ylabel('Loss')
plt.xlabel('Epochs')
plt.legend(loc='upper right')
plt.show()

plt.figure()
plt.plot(test_Y_array, label='Actual SoH', color='r')
plt.plot(yhat, label='Predicted SoH', color='g')
plt.axhline(y=0.8, linestyle='--', color='k', label='EOL Threshold')
plt.ylabel('SOH', fontsize=15)
plt.xlabel('Cycle', fontsize=15)
plt.title("SOH Prediction (Conv1D + GRU)", fontsize=15)
plt.legend(loc='upper right')
plt.show()

