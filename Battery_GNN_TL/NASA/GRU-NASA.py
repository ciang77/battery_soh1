import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *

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
    mat = loadmat('D:/pycharm/1DCNN-LSTM/' + battery + '.mat')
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
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()
B0005, cap5 = load_data('B0005')
B0006, cap6 = load_data('B0006')
B0007, cap7 = load_data('B0007')
B0008, cap8 = load_data('B0018')

selected_columns = [0, 2, 3, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

v7= cvt7[(cvt7['voltage_measured'] > 3.6999) & (cvt7['temperature_measured'] < 40)]
v5= cvt5[(cvt5['voltage_measured'] > 3.6999)  & (cvt5['temperature_measured'] < 40)]
v6= cvt6[(cvt6['voltage_measured'] > 3.6999)  & (cvt6['temperature_measured'] < 40)]


last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]
last_v6 = v6.groupby('cycle').last().reset_index()
last_vt6 = last_v6.iloc[:, 4]

dyj7 = last_vt7
dyj5 = last_vt5
dyj6 = last_vt6

capacity7=last_v7.iloc[:, 1]
capacity5=last_v5.iloc[:, 1]
capacity6=last_v6.iloc[:, 1]

'''
capacity7=capacity7.iloc[1:]
capacity5=capacity5.iloc[1:]
'''
first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)
'''
soh7.to_csv('D:/desktop/nasa7_soh.csv', index=False)
soh5.to_csv('D:/desktop/nasa5_soh.csv', index=False)
'''
max_temp_idx7 = cvt7.groupby('cycle')['temperature_measured'].idxmax()
f7=cvt7.loc[max_temp_idx7].reset_index(drop=True)
max_Temperature7=f7.iloc[:, 3]
maxt7=f7.iloc[:, 4]

max_temp_idx5 = cvt5.groupby('cycle')['temperature_measured'].idxmax()
f5=cvt5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 3]
maxt5=f5.iloc[:, 4]

max_temp_idx6 = cvt6.groupby('cycle')['temperature_measured'].idxmax()
f6=cvt6.loc[max_temp_idx6].reset_index(drop=True)
max_Temperature6=f6.iloc[:, 3]
maxt6=f6.iloc[:, 4]

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error

import torch
import torch.nn as nn

seq_length = 8  # 例如：10个时间步

# 函数：将一维Series转化为时间序列数据
def create_sequences(features, labels, seq_length):
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i + seq_length].values)  # 取seq_length长度的窗口
        y.append(labels[i + seq_length])            # 标签是序列最后一个点的值
    return np.array(X), np.array(y)

# 创建特征和标签对
dyj16, soh16 = create_sequences(dyj5, soh5, seq_length)
dyj15, soh15 = create_sequences(dyj7, soh7, seq_length)



# 将 NumPy 数组转换为 PyTorch 张量
trainx = torch.tensor(dyj15, dtype=torch.float32).unsqueeze(-1)  # 添加input_size维度
trainy = torch.tensor(soh15, dtype=torch.float32).unsqueeze(-1)  # 添加output_size维度

testx = torch.tensor(dyj16, dtype=torch.float32).unsqueeze(-1)  # 添加input_size维度
testy = torch.tensor(soh16, dtype=torch.float32).unsqueeze(-1)  # 添加output_size维度

# 创建 TensorDataset 和 DataLoader
dataset = TensorDataset(trainx, trainy)
datasettest = TensorDataset(testx, testy)
dataloader = DataLoader(dataset, batch_size=32)
test_loader = DataLoader(datasettest, batch_size=32)
# 定义 GRU 回归模型
class GRURegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRURegressor, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)  # out: (batch_size, seq_length, hidden_size)
        # 检查 out 的形状
        if out.dim() == 3:  # 期望是 3D 张量
            out = out[:, -1, :]  # 取最后一个时间步的输出
        elif out.dim() == 2:  # 如果是 2D 张量
            out = out[-1, :]  # 仅取最后一行数据
        else:
            raise ValueError(f"Unexpected GRU output shape: {out.shape}")
        out = self.fc(out)
        return out
# 模型超参数
input_size = 1          # 输入特征数（因为每个时间步只有一个特征）
hidden_size = 128       # GRU隐藏层单元数
num_layers = 3          # GRU层数
output_size = 1         # 输出特征数

# 创建 GRU 模型实例
model = GRURegressor(input_size, hidden_size, num_layers, output_size)

# 损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 训练模型
for epoch in range(80):  # 设置训练轮数
    for batch_X, batch_y in dataloader:
        # 前向传播
        outputs = model(batch_X)
        loss =criterion(outputs, batch_y)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item()}")

# 测试模型
model.eval()  # 设置模型为评估模式
predictions = []
true_values = []

with torch.no_grad():  # 关闭梯度计算
    for batch_X, batch_y in test_loader:
        outputs = model(batch_X)
        predictions.extend(outputs.squeeze().numpy())  # 将预测结果添加到列表
        true_values.extend(batch_y.squeeze().numpy())  # 将真实值添加到列表

# 计算测试集的均方误差 (MSE)
mse = mean_squared_error(soh16, predictions)
print(f"Test MSE: {mse}")

plt.figure(figsize=(8, 6))
plt.plot(predictions, '#EE2928', label='Prediction')
plt.plot(soh16, '#A55BA4', label='Actual')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()

array_data = np.array(predictions)
df = pd.DataFrame(array_data)
df.to_csv('D:/desktop/GRU-NASA2.csv', index=False, header=False)
print(f"Test MSE: {mse}")