import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.spatial import distance

# ==============================
# 1. 数据准备示例 (随机数据)
# ==============================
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ================== KNN 图构建 ==================
def build_knn_graph(features, k=5):
    """
    features: [num_nodes, num_features]
    returns: edge_index (2, num_edges)
    """
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(features)
    distances, indices = nbrs.kneighbors(features)
    edge_index = []
    num_nodes = features.shape[0]
    for i in range(num_nodes):
        for j in indices[i][1:]:  # 跳过自己
            edge_index.append([i, j])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    return edge_index

# ================== 模型定义 ==================
class TLGraphSAGE_GRU(nn.Module):
    def __init__(self, in_feats=2, sage_hidden=[32,16], gru_hidden=32, dropout=0.2):
        super(TLGraphSAGE_GRU, self).__init__()
        self.conv1 = SAGEConv(in_feats, sage_hidden[0])
        self.conv2 = SAGEConv(sage_hidden[0], sage_hidden[1])
        self.gru = nn.GRU(sage_hidden[1], gru_hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_hidden*2, 1)

    def forward(self, x, edge_index):
        x = F.leaky_relu(self.conv1(x, edge_index))
        x = F.leaky_relu(self.conv2(x, edge_index))
        x = x.unsqueeze(0)  # batch=1
        out, _ = self.gru(x)
        out = self.dropout(out.squeeze(0))
        out = self.fc(out)
        return out

# ================== 数据准备 ==================
# train_X, train_Y_array, test_X, test_Y_array 已经是你的数据
train_features = torch.tensor(train_X.squeeze(-1), dtype=torch.float).to(device)
train_labels = torch.tensor(train_Y_array, dtype=torch.float).to(device)

test_features = torch.tensor(test_X.squeeze(-1), dtype=torch.float).to(device)
test_labels = torch.tensor(test_Y_array, dtype=torch.float).to(device)

# ================== 源域预训练 ==================
edge_index_train = build_knn_graph(train_features.cpu().numpy(), k=5).to(device)

model = TLGraphSAGE_GRU(in_feats=train_features.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()
epochs_pretrain = 95

start_pretrain = time.time()
for epoch in range(epochs_pretrain):
    model.train()
    optimizer.zero_grad()
    output = model(train_features, edge_index_train)
    loss = criterion(output, train_labels)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 20 == 0:
        print(f"[Pretrain] Epoch {epoch+1}/{epochs_pretrain}, Loss={loss.item():.6f}")
end_pretrain = time.time()
pretrain_time = end_pretrain - start_pretrain
print(f"Source domain pretrain time: {pretrain_time:.2f}s")

# ================== 目标域微调 (前30%) ==================
num_finetune = max(1, int(0.3 * test_features.shape[0]))
fine_tune_features = test_features[:num_finetune]
fine_tune_labels = test_labels[:num_finetune]
edge_index_finetune = build_knn_graph(fine_tune_features.cpu().numpy(), k=5).to(device)

# 冻结 GraphSAGE 层
for param in model.conv1.parameters():
    param.requires_grad = False
for param in model.conv2.parameters():
    param.requires_grad = False

optimizer_ft = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
epochs_finetune = 100

start_finetune = time.time()
for epoch in range(epochs_finetune):
    model.train()
    optimizer_ft.zero_grad()
    output = model(fine_tune_features, edge_index_finetune)
    loss = criterion(output, fine_tune_labels)
    loss.backward()
    optimizer_ft.step()
    if (epoch+1) % 20 == 0:
        print(f"[Finetune] Epoch {epoch+1}/{epochs_finetune}, Loss={loss.item():.6f}")
end_finetune = time.time()
finetune_time = end_finetune - start_finetune
print(f"Target domain finetune time: {finetune_time:.2f}s")

# ================== 测试 (剩余70%) ==================
test_features_remain = test_features[num_finetune:]
test_labels_remain = test_labels[num_finetune:]
edge_index_test = build_knn_graph(test_features_remain.cpu().numpy(), k=5).to(device)

model.eval()
start_test = time.time()
with torch.no_grad():
    y_pred = model(test_features_remain, edge_index_test).cpu().numpy()
end_test = time.time()
test_time = end_test - start_test

rmse = np.sqrt(mean_squared_error(test_labels_remain.cpu().numpy(), y_pred))
mae = mean_absolute_error(test_labels_remain.cpu().numpy(), y_pred)

print(f"Test RMSE: {rmse:.4f}, MAE: {mae:.4f}")
print(f"Test runtime: {test_time:.2f}s")
print(f"Total runtime: {pretrain_time + finetune_time + test_time:.2f}s")


# ================== 找最优循环的训练函数 ==================
def train_model_best(model, features, labels, edge_index, optimizer, criterion, max_epochs=200):
    best_loss = float('inf')
    best_epoch = 0
    best_model_state = None
    start_time = time.time()

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        output = model(features, edge_index)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_epoch = epoch + 1
            best_model_state = model.state_dict()

        if (epoch+1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{max_epochs}, Loss={loss.item():.6f}, Best Loss={best_loss:.6f} at epoch {best_epoch}")

    end_time = time.time()
    # 恢复最优模型参数
    model.load_state_dict(best_model_state)
    return end_time - start_time, best_epoch, best_loss

# ================== 源域预训练 ==================
edge_index_train = build_knn_graph(train_features.cpu().numpy(), k=5).to(device)
model = TLGraphSAGE_GRU(in_feats=train_features.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

pretrain_time, pretrain_best_epoch, pretrain_best_loss = train_model_best(
    model, train_features, train_labels, edge_index_train, optimizer, criterion, max_epochs=200
)
print(f"Source pretrain: time={pretrain_time:.2f}s, best_epoch={pretrain_best_epoch}, best_loss={pretrain_best_loss:.6f}")

# ================== 目标域微调 (前30%) ==================
num_finetune = max(1, int(0.3 * test_features.shape[0]))
fine_tune_features = test_features[:num_finetune]
fine_tune_labels = test_labels[:num_finetune]
edge_index_finetune = build_knn_graph(fine_tune_features.cpu().numpy(), k=5).to(device)

# 冻结 GraphSAGE 层，实现逐层解冻
for param in model.conv1.parameters():
    param.requires_grad = False
for param in model.conv2.parameters():
    param.requires_grad = False

optimizer_ft = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

finetune_time, finetune_best_epoch, finetune_best_loss = train_model_best(
    model, fine_tune_features, fine_tune_labels, edge_index_finetune, optimizer_ft, criterion, max_epochs=100
)
print(f"Target finetune: time={finetune_time:.2f}s, best_epoch={finetune_best_epoch}, best_loss={finetune_best_loss:.6f}")

# ================== 测试 (剩余70%) ==================
test_features_remain = test_features[num_finetune:]
test_labels_remain = test_labels[num_finetune:]
edge_index_test = build_knn_graph(test_features_remain.cpu().numpy(), k=5).to(device)

model.eval()
start_test = time.time()
with torch.no_grad():
    y_pred = model(test_features_remain, edge_index_test).cpu().numpy()
end_test = time.time()
test_time = end_test - start_test

rmse = np.sqrt(mean_squared_error(test_labels_remain.cpu().numpy(), y_pred))
mae = mean_absolute_error(test_labels_remain.cpu().numpy(), y_pred)

print(f"Test RMSE: {rmse:.4f}, MAE: {mae:.4f}")
print(f"Test runtime: {test_time:.2f}s")
print(f"Total runtime: {pretrain_time + finetune_time + test_time:.2f}s")

import tempfile
import os
import torch

# 临时文件
_, temp_fname = tempfile.mkstemp('.pt')  # PyTorch一般用.pt

# 保存模型参数
torch.save(model.state_dict(), temp_fname)

# 获取大小
model_size_kb = os.path.getsize(temp_fname) / 1024
print(f"模型资源消耗（模型大小）: {model_size_kb:.2f} KB")

# 删除文件
os.close(_)
os.remove(temp_fname)
