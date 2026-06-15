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


# 加入高斯噪声
sigma_low = 0.03
sigma_medium = 0.07
sigma_large = 0.15

noise_low = np.random.normal(0, sigma_low, len(df['voltage_measured']))
df['voltage_noisy'] = df['voltage_measured'] + noise_low


c = df[(df['voltage_noisy'] > 3.49) & (df['voltage_noisy'] < 3.51)]
result_df = c.drop_duplicates(subset='cycle')
dyj = result_df.iloc[:, 3]


# 提取等压降时间，4.2-3.5 B0005
selected_columns = [0,2,3,8]
cvt5=B0005.iloc[:, selected_columns]
df5 = pd.DataFrame(cvt5)
df5['voltage_noisy'] = df5['voltage_measured'] + noise_low

c5 = df5[(df5['voltage_noisy'] > 3.49) & (df5['voltage_noisy'] < 3.51)]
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

pearson_corr18 = dyj5.corr(pre_soh1)
print("等压降时间：", pearson_corr18)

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

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
import time
import numpy as np
import matplotlib.pyplot as plt

def run_experiment_gru(train_X, train_Y, test_X, test_Y, epochs=100, batch_size=16):
    input_shape = (train_X.shape[1], train_X.shape[2])
    model = Sequential()

    # 卷积层，使用更大的卷积核 (kernel_size=3) 提取更复杂的特征
    model.add(Conv1D(64, kernel_size=3, strides=1, activation='relu', input_shape=input_shape, padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))

    # 增加一个卷积层
    model.add(Conv1D(128, kernel_size=3, strides=1, activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))

    # 双向 LSTM 层
    model.add(Bidirectional(LSTM(64, return_sequences=True)))
    model.add(Dropout(0.4))

    # 另一个双向 LSTM 层
    model.add(Bidirectional(LSTM(32)))
    model.add(Dropout(0.4))

    # 全连接层，输出预测
    model.add(Dense(1))

    # 编译模型，使用 Adam 优化器
    model.compile(loss='mae', optimizer=Adam(learning_rate=0.001))

    start_time = time.time()
    # 训练模型
    history = model.fit(train_X, train_Y, epochs=epochs, batch_size=batch_size,
                        validation_data=(test_X, test_Y), verbose=1, shuffle=False)
    end_time = time.time()

    # 预测
    yhat = model.predict(test_X, verbose=0)

    # 计算评估指标
    rmse = np.sqrt(mean_squared_error(test_Y, yhat))
    mae = mean_absolute_error(test_Y, yhat)
    mape = mean_absolute_percentage_error(test_Y, yhat)
    r2 = r2_score(test_Y, yhat)
    runtime = end_time - start_time

    return rmse, mae, mape, r2, runtime, history, yhat

# ========== 多次实验，统计结果 ==========

num_runs = 5
rmse_list, mae_list, mape_list, r2_list, runtime_list = [], [], [], [], []

for i in range(num_runs):
    rmse, mae, mape, r2, runtime, history, yhat = run_experiment_gru(train_X, train_Y, test_X, test_Y)
    rmse_list.append(rmse)
    mae_list.append(mae)
    mape_list.append(mape)
    r2_list.append(r2)
    runtime_list.append(runtime)
    print(f"Run {i+1}: RMSE={rmse:.3f}, MAE={mae:.3f}, MAPE={mape:.3f}%, R²={r2:.3f}, Time={runtime:.2f}s")

print("\n=== 统计结果 ===")
print(f"平均 RMSE: {np.mean(rmse_list):.4f}, 标准差: {np.std(rmse_list):.4f}")
print(f"平均 MAE: {np.mean(mae_list):.4f}, 标准差: {np.std(mae_list):.4f}")
print(f"平均 MAPE: {np.mean(mape_list):.4f}%, 标准差: {np.std(mape_list):.4f}")
print(f"平均 R²: {np.mean(r2_list):.4f}, 标准差: {np.std(r2_list):.4f}")
print(f"平均训练时间: {np.mean(runtime_list):.2f}s, 标准差: {np.std(runtime_list):.2f}s")

# ========== 最后一次实验的曲线可视化 ==========

plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('Model Loss Curve (Conv1D + Bidirectional LSTM)')
plt.ylabel('Loss')
plt.xlabel('Epochs')
plt.legend(loc='upper right')
plt.show()

plt.figure()
plt.plot(test_Y, label='Actual SoH', color='r')
plt.plot(yhat, label='Predicted SoH', color='g')
plt.axhline(y=0.8, linestyle='--', color='k', label='EOL Threshold')
plt.ylabel('SOH', fontsize=15)
plt.xlabel('Cycle', fontsize=15)
plt.title("SOH Prediction (Conv1D + Bidirectional LSTM)", fontsize=15)
plt.legend(loc='upper right')
plt.show()
