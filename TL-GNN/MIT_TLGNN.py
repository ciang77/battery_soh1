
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
epochs_pretrain = 200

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

