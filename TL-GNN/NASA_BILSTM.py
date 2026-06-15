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
SINGLE_ATTENTION_VECTOR = False
def create_dataset(dataset, look_back):
    '''
    Processing the data
    '''
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]

        dataX.append(a)
        dataY.append(dataset[i + look_back, :])
    TrainX = np.array(dataX)
    Train_Y = np.array(dataY)

    return TrainX, Train_Y

def NormalizeMult(data):
    # normalize used for denormalization
    data = np.array(data)
    normalize = np.arange(2 * data.shape[1], dtype='float64')

    normalize = normalize.reshape(data.shape[1], 2)
    print(normalize.shape)
    for i in range(0, data.shape[1]):
        # Column i
        list = data[:, i]
        listlow, listhigh = np.percentile(list, [0, 100])
        # print(i)
        normalize[i, 0] = listlow
        normalize[i, 1] = listhigh
        delta = listhigh - listlow
        if delta != 0:
            # Row j
            for j in range(0, data.shape[0]):
                data[j, i] = (data[j, i] - listlow) / delta
    return data, normalize

def load_data(battery):
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
    counter = 0
    dataset = []
    capacity_data = []

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'discharge':
            ambient_temperature = row['ambient_temperature'][0][0]

            data = row['data']
            capacity = data[0][0]['Capacity'][0][0]

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                voltage_measured = data[0][0]['Voltage_measured'][0][j]
                current_measured = data[0][0]['Current_measured'][0][j]
                temperature_measured = data[0][0]['Temperature_measured'][0][j]
                current_load = data[0][0]['Current_load'][0][j]
                voltage_load = data[0][0]['Voltage_load'][0][j]
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature, capacity,
                                voltage_measured, current_measured,
                                temperature_measured, current_load,
                                voltage_load, Time])

            capacity_data.append([counter + 1, ambient_temperature, capacity])
            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'capacity', 'voltage_measured',
                                       'current_measured', 'temperature_measured',
                                       'current_load', 'voltage_load', 'Time'])

    capacity_data_df = pd.DataFrame(data=capacity_data,
                                    columns=['cycle', 'ambient_temperature',
                                             'capacity'])
    grouped_data = dataset_df.groupby(['cycle'])
    average_data = grouped_data[['voltage_measured', 'capacity', 'current_measured', 'temperature_measured',
                                 'current_load', 'voltage_load', 'Time']].mean().reset_index()

    # 随机保留一行并删除其余重复行
    # dataset_df = dataset_df.sample(frac=1)  # Shuffle the rows
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'])
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    return [dataset_df, capacity_data_df]
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()

B0005,cap1= load_data('B0005')
B0006,cap= load_data('B0006')
B0007,cap= load_data('B0007')
B0018,cap= load_data('B0018')

# 等压降时间和最大温度对应的时间
# 提取等压降时间，（4.2-3.5） B0007
selected_columns = [0,2,3,8]
cvt=B0007.iloc[:, selected_columns]

df = pd.DataFrame(cvt)
c = df[(df['voltage_measured'] > 3.49) & (df['voltage_measured'] < 3.51)]
result_df = c.drop_duplicates(subset='cycle')
dyj = result_df.iloc[:, 3]


# 提取等压降时间，4.2-3.5 B0005
selected_columns = [0,2,3,8]
cvt5=B0005.iloc[:, selected_columns]
df5 = pd.DataFrame(cvt5)
c5 = df5[(df5['voltage_measured'] > 3.49) & (df5['voltage_measured'] < 3.51)]
result_df5 = c5.drop_duplicates(subset='cycle')
dyj5 = result_df5.iloc[:, 3]
dyj5 = dyj5.reset_index(drop=True)
dyj=dyj.reset_index(drop=True)

# 提取最大温度对应的时间
sel= [0,2,5,8]
mvt=B0007.iloc[:, sel]
dfm = pd.DataFrame(mvt)
max_temp_idx = dfm.groupby('cycle')['temperature_measured'].idxmax()
# 使用索引提取相应的行，并重新设置索引
result_df = dfm.loc[max_temp_idx].reset_index(drop=True)
# 将索引加一
result_df.index += 1
maxt=result_df.iloc[:, 3]

sel1 = [0,2,5,8]
mvt5=B0005.iloc[:, sel1]
dfm5 = pd.DataFrame(mvt5)
max_temp_idx5 = dfm5.groupby('cycle')['temperature_measured'].idxmax()
# 使用索引提取相应的行，并重新设置索引
result_df5 = dfm5.loc[max_temp_idx5].reset_index(drop=True)
# 将索引加一
result_df5.index += 1
maxt5=result_df5.iloc[:, 3]

'''
# 画等压降时间的变化趋势图
plt.plot(dyj, label='B0007', color='k')
plt.plot(dyj5,  label='B0005', color='g')
plt.ylabel('constant voltage drop time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( " constant voltage drop time trend", fontsize = 15)
plt.legend(loc='upper right')
plt.show()
# 画最大温度对应时间的变化趋势图
plt.plot(maxt, label='B0007', color='r')
plt.plot(maxt5,  label='B0005', color='g')
plt.ylabel('peak temperature time of discharge state', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( " peak temperature time of discharge state trend", fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''

dyj = dyj.reset_index(drop=True)
maxt = maxt.reset_index(drop=True)
dyj5 = dyj5.reset_index(drop=True)
maxt5 = maxt5.reset_index(drop=True)
zu = pd.concat([maxt, dyj], axis=1)
zu5 = pd.concat([maxt5, dyj5], axis=1)

correlation_coefficients = np.corrcoef(zu.T)

# 保存结果为一个新的数组
result_array = correlation_coefficients[0, 1:]

print("每一行两个特征的皮尔逊相关系数数组：")
print(result_array)

'''
# 在最左边添加一列，从0开始
data_with_left_column = np.c_[np.arange(zu.shape[0]), zu]
# 在最右边添加一列，全是0
data_with_both_columns = np.column_stack((data_with_left_column, np.full(zu.shape[0], 0.99689311)))
data_with_both_columns_and_zeros = np.column_stack((data_with_both_columns, np.zeros(zu.shape[0])))
data_with_right_column = np.column_stack((data_with_both_columns_and_zeros, np.arange(1, zu.shape[0] + 1)))
node = pd.DataFrame(data_with_right_column, columns=['Index', 'u', 'i', 'ts', 'label', 'idx'])
# 保存为CSV文件
node.to_csv('D:/desktop/node7.csv', index=False)node.to_csv('D:/desktop/node7.csv', index=False)
'''


scaler = MinMaxScaler()
# 使用 fit_transform 对所有列进行归一化
norm = pd.DataFrame(scaler.fit_transform(zu), columns=zu.columns)
norm5 = pd.DataFrame(scaler.fit_transform(zu5), columns=zu5.columns)

target_labels = result_df.iloc[:, 1]
first_element = target_labels.iloc[0]
pre_soh = (target_labels / first_element)

target_labels1 =result_df5.iloc[:, 1]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)
'''
pre_soh.to_csv('D:/desktop/soh7.csv', index=False)
pre_soh1.to_csv('D:/desktop/soh5.csv', index=False)
'''
train_Y=pre_soh
train_Y_array = train_Y.values
train_Y_array = train_Y_array.reshape((train_Y_array.shape[0], 1))
test_Y=pre_soh1
test_Y_array = test_Y.values
test_Y_array = test_Y_array.reshape((test_Y_array.shape[0], 1))

train_X=norm
train_X= train_X.values[:, :, np.newaxis]
test_X=norm5
test_X = test_X.values[:, :, np.newaxis]



input_shape = (2,1)
model = Sequential()
model.add(Conv1D(64, kernel_size=1, strides=3, activation='relu', input_shape=input_shape))
model.add(LSTM(64))
model.add(Dense(1))
model.compile(loss='mae', optimizer='adam')
history = model.fit(train_X, train_Y_array, epochs=200, batch_size=20, validation_data=(test_X, test_Y_array), verbose=1, shuffle = False)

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


import tempfile
import os

# 临时文件
_, temp_fname = tempfile.mkstemp('.h5')

# 保存模型
model.save(temp_fname)

# 获取大小
model_size_kb = os.path.getsize(temp_fname) / 1024
print(f"模型资源消耗（模型大小）: {model_size_kb:.2f} KB")

# 删除文件（确保文件关闭）
os.close(_)
os.remove(temp_fname)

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
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, LSTM, Dense, Bidirectional
# ========== 单次实验函数 ==========
def run_experiment_gru(train_X, train_Y, test_X, test_Y, epochs=200, batch_size=16):
    input_shape = (train_X.shape[1], train_X.shape[2])
    model = Sequential()
    model.add(Conv1D(64, kernel_size=1, strides=3, activation='relu', input_shape=input_shape))
    model.add(Bidirectional(LSTM(32)))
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
