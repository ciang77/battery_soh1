

from torch.utils.data import DataLoader, TensorDataset


import pandas as pd

from sklearn.metrics import mean_squared_error


import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
plt.rc('font', family='Times New Roman')



##### 导入同济数据

cy15=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY35-05_1-#2.csv')
cy16=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY35-05_1-#1.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#4.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]

result15 = xj15.groupby('cycle number').last().reset_index()
#result15= result15[(result15['Q discharge/mA.h'] > 1000)]

capacity15 = result15.iloc[:, 3]
first_element15 = capacity15.iloc[0]
soh15 = (capacity15 / first_element15)

result16 = xj16.groupby('cycle number').last().reset_index()
#result16= result16[(result16['Q discharge/mA.h'] > 1000)]
capacity16 = result16.iloc[:, 3]
first_element16 = capacity16.iloc[0]
soh16 = (capacity16 / first_element16)

result18 = xj18.groupby('cycle number').last().reset_index()
capacity18 = result18.iloc[:, 3]
first_element18 = capacity18.iloc[0]
soh18 = (capacity18 / first_element18)


import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from scipy.interpolate import CubicSpline


def replace_values_below_threshold(series, threshold=0.4):
    # 将 Series 转换为 NumPy 数组
    data = series.values
    repaired_data = np.copy(data)

    # 对小于阈值的点进行修复
    for i, value in enumerate(data):
        if value < threshold:
            # 找到周围的三个值的索引
            neighbors = []
            if i - 1 >= 0:
                neighbors.append(repaired_data[i - 1])
            if i + 1 < len(data):
                neighbors.append(repaired_data[i + 1])
            if i - 2 >= 0:
                neighbors.append(repaired_data[i - 2])
            if i + 2 < len(data):
                neighbors.append(repaired_data[i + 2])

            # 使用周围的三个值的均值代替小于阈值的点
            if neighbors:
                repaired_data[i] = np.mean(neighbors)

    # 将修复后的数据转换回 Series
    repaired_series = pd.Series(repaired_data, index=series.index)

    return repaired_series
soh15 = replace_values_below_threshold(soh15)
soh16 = replace_values_below_threshold(soh16)






selected_columns1 = [0,2,4,8]
tj15=cy15.iloc[:, selected_columns1]
tj16=cy16.iloc[:, selected_columns1]
tj18=cy18.iloc[:, selected_columns1]

v15 = tj15[(tj15['Ecell/V'] > 3.3999) & (tj15['Ecell/V'] < 3.720)& (tj15['Q discharge/mA.h'] < 10)]
v16 = tj16[(tj16['Ecell/V'] > 3.3999) & (tj16['Ecell/V'] < 3.720)& (tj16['Q discharge/mA.h'] < 10)]
v18 = tj18[(tj18['Ecell/V'] > 3.3999) & (tj18['Ecell/V'] < 3.720)& (tj18['Q discharge/mA.h'] < 10)]

fv15 = v15.groupby('cycle number').first().reset_index()
fvt15 = fv15.iloc[:, 1]
fv16 = v16.groupby('cycle number').first().reset_index()
fvt16 = fv16.iloc[:, 1]
fv18= v18.groupby('cycle number').first().reset_index()
fvt18 = fv18.iloc[:, 1]

last_v15 = v15.groupby('cycle number').last().reset_index()
last_vt15 = last_v15.iloc[:, 1]
last_v16 = v16.groupby('cycle number').last().reset_index()
last_vt16 = last_v16.iloc[:, 1]
last_v18 = v18.groupby('cycle number').last().reset_index()
last_vt18 = last_v18.iloc[:, 1]

dyj15=last_vt15-fvt15
dyj16=last_vt16-fvt16
dyj18=last_vt18-fvt18

dyj15 = replace_values_below_threshold(dyj15)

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
for epoch in range(50):  # 设置训练轮数
    for batch_X, batch_y in dataloader:
        # 前向传播
        outputs = model(batch_X)
        loss =alpha*wasserstein_distance(outputs, batch_y)+criterion(outputs, batch_y)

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

dyj16_tensor = torch.tensor(dyj16, dtype=torch.float32)
dyj16_tensor = dyj16_tensor.unsqueeze(0)

dyj15_tensor = torch.tensor(dyj15, dtype=torch.float32)
dyj15_tensor = dyj15_tensor.unsqueeze(0)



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
df.to_csv('D:/desktop/DA_GATGRU/NCA/nca_35/gru.csv', index=False, header=False)
'''

array_data = np.array(predictions)
df = pd.DataFrame(array_data)
#df.to_csv('D:/desktop/DA_GATGRU/NCA/nca_35/gru_da1.csv', index=False, header=False)
print(f"Test MSE: {mse}")
