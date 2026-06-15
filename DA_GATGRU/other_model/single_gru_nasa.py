
import torch_geometric

from itertools import chain

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import pandas as pd
from torch.utils.data import TensorDataset
from torch_geometric.data import Data

from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, GATv2Conv

from torch_geometric.nn import global_mean_pool
import argparse
import pandas as pd

from sklearn.metrics import mean_squared_error


import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
plt.rc('font', family='Times New Roman')


import torch_geometric

from itertools import chain

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import pandas as pd
from torch_geometric.data import Data

from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, GATv2Conv

from torch_geometric.nn import global_mean_pool
import argparse
import pandas as pd

from sklearn.metrics import mean_squared_error


import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
plt.rc('font', family='Times New Roman')


##### 导入同济数据
soh15=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa7_soh.csv',header=None)
soh16=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa5_soh.csv',header=None)


dyj15=pd.read_csv('D:/desktop/DA_GATGRU/NASA/dyj7.csv',header=None)
dyj16=pd.read_csv('D:/desktop/DA_GATGRU/NASA/dyj5.csv',header=None)

soh16=soh16.iloc[:, 0]
soh15=soh15.iloc[:, 0]
dyj16=dyj16.iloc[:, 0]
dyj15=dyj15.iloc[:, 0]


seq_length = 8  # 例如：10个时间步

# 函数：将一维Series转化为时间序列数据
def create_sequences(features, labels, seq_length):
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i + seq_length].values)  # 取seq_length长度的窗口
        y.append(labels[i + seq_length])            # 标签是序列最后一个点的值
    return np.array(X), np.array(y)

# 创建特征和标签对
dyj16, soh16 = create_sequences(dyj16, soh16, seq_length)
dyj15, soh15 = create_sequences(dyj15, soh15, seq_length)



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
hidden_size = 128        # GRU隐藏层单元数
num_layers = 2          # GRU层数
output_size = 1         # 输出特征数

# 创建 GRU 模型实例
model = GRURegressor(input_size, hidden_size, num_layers, output_size)

def wasserstein_distance(pred, target):
    pred_sorted, _ = torch.sort(pred, dim=0)
    target_sorted, _ = torch.sort(target, dim=0)
    return torch.mean(torch.abs(pred_sorted - target_sorted))

alpha=0.3
# 损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 训练模型
for epoch in range(60):  # 设置训练轮数
    for batch_X, batch_y in dataloader:
        # 前向传播
        outputs = model(batch_X)
        loss =alpha*wasserstein_distance(outputs, batch_y)+criterion(outputs, batch_y)
        #loss =  criterion(outputs, batch_y)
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
'''
array_data = np.array(predictions)
df = pd.DataFrame(array_data)
df.to_csv('D:/desktop/DA_GATGRU/NASA/nasa75/gru.csv', index=False, header=False)
'''

array_data = np.array(predictions)
df = pd.DataFrame(array_data)
# df.to_csv('D:/desktop/DA_GATGRU/NASA/nasa75/gru_da1.csv', index=False, header=False)

print(f"Test MSE: {mse}")
