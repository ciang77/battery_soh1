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


# 用于生成训练数据，将输入数据按照给定的时间步数（look_back）进行切割，并构建成训练集的样本和目标。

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




selected_columns = [0, 2, 3, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]

v7= cvt7[(cvt7['voltage_measured'] > 3.6999) & (cvt7['temperature_measured'] < 40)]
v5= cvt5[(cvt5['voltage_measured'] > 3.6999)  & (cvt5['temperature_measured'] < 40)]



last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]

dyj7 = last_vt7
dyj5 = last_vt5


capacity7=last_v7.iloc[:, 1]
capacity5=last_v5.iloc[:, 1]

first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

pearson_corr5 = dyj5.corr(soh5)
print("等压降时间：", pearson_corr5)
pearson_corr29 = dyj7.corr(soh7)
print("等压降时间：", pearson_corr29)
plt.rcParams['font.family'] = 'Times New Roman'


#soh7.to_csv('D:/desktop/graph/nasa7_soh.csv', index=False)
#soh5.to_csv('D:/desktop/graph/nasa5_soh.csv', index=False)

max_temp_idx7 = cvt7.groupby('cycle')['temperature_measured'].idxmax()
f7=cvt7.loc[max_temp_idx7].reset_index(drop=True)
max_Temperature7=f7.iloc[:, 3]
maxt7=f7.iloc[:, 4]

max_temp_idx5 = cvt5.groupby('cycle')['temperature_measured'].idxmax()
f5=cvt5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 3]
maxt5=f5.iloc[:, 4]



'''
p_maxt5= dyj5.corr(soh5)
print("等压降时间：", p_maxt5)
p_maxt7 = dyj7.corr(soh7)
print("等压降时间：", p_maxt7)

plt.plot(maxt5, label='ch5', color='g')
plt.plot(maxt7, label='ch7', color='r')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''

import pandas as pd
import numpy as np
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
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init


qd_30 = dyj5.quantile(0.7)
X1 = dyj5[dyj5 <= qd_30]

qm_30 = maxt5.quantile(0.7)
X2 = maxt5[maxt5 <= qm_30]

ql_30 = soh5.quantile(0.7)
Y1 =soh5[soh5 <= ql_30]


from sklearn.model_selection import train_test_split

# 设置划分比例，例如，70% 作为训练集，30% 作为测试集
train_percentage = 0.5
test_percentage = 1 - train_percentage

# 使用 train_test_split 方法进行随机划分，分别对两个特征和一个标签进行划分
x1_train, x1_test, x2_train, x2_test, y_train, y_test = train_test_split(dyj5, maxt5, soh5, test_size=test_percentage, random_state=42)


scaler = MinMaxScaler()
features2 = dyj7.values.reshape(-1, 1)
features4 = maxt7.values.reshape(-1, 1)

features2 = scaler.fit_transform(features2)
features4 = scaler.fit_transform(features4)

features2=torch.FloatTensor(features2)
features4=torch.FloatTensor(features4)


labels7 =soh7.values
labels5=soh5.values
Y1=Y1.values
y_train=y_train.values

labels = torch.FloatTensor(labels7)
labels5 = torch.FloatTensor(labels5)
Y1=torch.FloatTensor(Y1)
y_train=torch.FloatTensor(y_train)

test_features2 = dyj5.values.reshape(-1, 1)
test_features4 = maxt5.values.reshape(-1, 1)
X1=X1.values.reshape(-1, 1)
X2=X2.values.reshape(-1, 1)
x1_train=x1_train.values.reshape(-1, 1)
x2_train=x2_train.values.reshape(-1, 1)

test_features2 =scaler.fit_transform(test_features2)
test_features4 =scaler.fit_transform(test_features4)
X1=scaler.fit_transform(X1)
X2=scaler.fit_transform(X2)
x1_train=scaler.fit_transform(x1_train)
x2_train=scaler.fit_transform(x2_train)

test_features2 = torch.FloatTensor(test_features2)
test_features4 = torch.FloatTensor(test_features4)
X1=torch.FloatTensor(X1)
X2=torch.FloatTensor(X2)
x1_train=torch.FloatTensor(x1_train)
x2_train=torch.FloatTensor(x2_train)

def build_knn_graph(features1, features2, k):
    # 计算特征之间的欧氏距离
    dist_matrix = np.sqrt(((features1[:, None, :] - features1) ** 2).sum(-1) + ((features2[:, None, :] - features2) ** 2).sum(-1))
    # 找到每个节点的 k 个最近邻
    _, indices = torch.topk(torch.tensor(dist_matrix, dtype=torch.float32).clone().detach(), k=k + 1, largest=False)

    # 构建图
    src = np.repeat(np.arange(len(features1)), k)
    dst = indices[:, 1:].flatten()
    return dgl.graph((src, dst), num_nodes=len(features1))

class Graphsage(nn.Module):
    def __init__(self, in_feats, hidden_size):
        super(Graphsage, self).__init__()
        self.conv1 = dglnn.SAGEConv(in_feats , hidden_size, 'mean')
        self.conv2 = dglnn.SAGEConv(hidden_size, hidden_size, 'mean')
        self.conv3 = dglnn.SAGEConv(hidden_size, 1, 'mean')

    def forward(self, g, features1, features2):
        combined_features = torch.cat((features1, features2), dim=1)
        x = self.conv1(g, combined_features)
        x = F.leaky_relu(x)
        x = self.conv2(g, x)
        x = F.leaky_relu(x)
        x = self.conv3(g, x)
        return x



k= 2
graph = build_knn_graph(features2, features4, k)
test_graph = build_knn_graph(test_features2, test_features4, k)
graph1=build_knn_graph(X1, X2, k)
graph_train=build_knn_graph(x1_train, x2_train, k)

model = Graphsage(in_feats=2, hidden_size=40)
#criterion = nn.L1Loss()
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.06)
num_epochs=200

# 第一个训练循环
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    predictions = model(graph, features2, features4).squeeze()
    loss = criterion(predictions, labels)
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')

# 在目标数据集上进行测试
model.eval()
with torch.no_grad():
    target_outputs = model(test_graph, test_features2, test_features4).squeeze()
    target_loss = criterion(target_outputs, labels5)
    print(f'Target Test Loss: {target_loss.item():.6f}')

from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels5, target_outputs))
print('Test RMSE: %.6f' % rmse)
mae = mean_absolute_error(labels5,target_outputs)
print('Test MAE: %.6f' % mae)

from sklearn.metrics import r2_score
# 计算决定系数
r_squared = r2_score(labels5,target_outputs)
print('Test R^2: %.6f' % r_squared)

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

mape = mean_absolute_percentage_error(labels5, target_outputs)
print("MAPE:", mape)

import pandas as pd

import os
import pandas as pd


import os
import pandas as pd

def save_predictions_to_csv(target_outputs, rmse, mae, filename):
    # 创建 DataFrame，将 target_outputs、rmse 和 mae 作为列添加进去
    df = pd.DataFrame({'Prediction': target_outputs, 'RMSE': rmse, 'MAE': mae})

    # 检查文件是否存在
    if os.path.exists(filename):
        # 获取文件名和路径的组成部分
        path, ext = os.path.splitext(filename)
        dir_name, file_name = os.path.split(path)

        # 构建新的文件名，添加后缀 '_1' 表示第一次保存的数据，'_2' 表示第二次保存的数据，以此类推
        i = 1
        new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")
        while os.path.exists(new_filename):
            i += 1
            new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")

        # 保存到新的文件中
        df.to_csv(new_filename, index=False)
    else:
        # 如果文件不存在，则创建一个新文件并保存数据
        df.to_csv(filename, index=False)

# 调用函数保存测试预测结果
save_predictions_to_csv(target_outputs, rmse, mae, 'D:/desktop/nasa_graphsage.csv')


plt.plot(target_outputs, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
plt.plot(labels, label='train', color='k')
plt.ylabel('SOH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "SOH Predictions", fontsize = 19)
plt.legend(loc='upper right')
plt.show()

