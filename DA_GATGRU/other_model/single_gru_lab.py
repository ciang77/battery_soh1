
from torch.utils.data import DataLoader, TensorDataset


import matplotlib.pyplot as plt

plt.rc('font', family='Times New Roman')



import numpy as np

import pandas as pd


import matplotlib.pyplot as plt
import torch
import torch.nn as nn


from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
# channel2=pd.read_csv('D:/desktop/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
# channel4=pd.read_csv('D:/desktop/ch4.csv', encoding='gbk')
# channel5=pd.read_csv('D:/desktop/ch5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab_data/ch6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab_data/ch8.csv', encoding='gbk')

cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)


cap6=channel7[channel7['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(353)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)


cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)

selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]
cvt3 = cap6.iloc[:, selected_columns]
cvt4 = cap8.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]
v3= cvt3[(cvt3['电流(A)'] > 0)]
v4= cvt4[ (cvt4['电流(A)'] > 0)]


def time_to_seconds(time_str):
    hours, minutes, seconds = map(int, time_str.split(':'))
    return hours * 3600 + minutes * 60 + seconds

# 获取第三列 (time列)
time_column = v1.iloc[:, 1]
seconds_column = time_column.apply(time_to_seconds)
v1.iloc[:, 1] = seconds_column

time_column2 = v2.iloc[:, 1]
seconds_column2 = time_column2.apply(time_to_seconds)
v2.iloc[:, 1] = seconds_column2

time_column3 = v3.iloc[:, 1]
seconds_column3 = time_column3.apply(time_to_seconds)
v3.iloc[:, 1] = seconds_column3

time_column4 = v4.iloc[:, 1]
seconds_column4 = time_column4.apply(time_to_seconds)
v4.iloc[:, 1] = seconds_column4



last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:-1,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:-1,1]

last_v3 = v3.groupby('循环号').last().reset_index()
last_vt3= last_v3.iloc[:-1,1]

last_v4 = v4.groupby('循环号').last().reset_index()
last_vt4= last_v4.iloc[:-1,1]


seq_length = 8  # 例如：10个时间步

# 函数：将一维Series转化为时间序列数据
def create_sequences(features, labels, seq_length):
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i + seq_length].values)  # 取seq_length长度的窗口
        y.append(labels[i + seq_length])            # 标签是序列最后一个点的值
    return np.array(X), np.array(y)

# 创建特征和标签对
dyj16, soh16 = create_sequences(last_vt1, soh1, seq_length)
dyj15, soh15 = create_sequences(last_vt2, soh3, seq_length)

dyj15 = np.array(dyj15, dtype=np.float32)
soh15 = np.array(soh15, dtype=np.float32)

dyj16 = np.array(dyj16, dtype=np.float32)
soh16 = np.array(soh16, dtype=np.float32)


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
num_layers = 3          # GRU层数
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
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 训练模型
for epoch in range(60):  # 设置训练轮数
    for batch_X, batch_y in dataloader:
        # 前向传播
        outputs = model(batch_X)
        # loss =alpha*wasserstein_distance(outputs, batch_y)+criterion(outputs, batch_y)
        loss =  criterion(outputs, batch_y)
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


print(f"Test MSE: {mse}")