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
SINGLE_ATTENTION_VECTOR = False
def create_dataset(dataset, look_back):
    '''
    Processing the data
    '''
    dataX, dataY = [], []
    for i in range(len(dataset)-look_back-1):
        a = dataset[i:(i + look_back), :]


        dataX.append(a)
        dataY.append(dataset[i + look_back,:])
    TrainX = np.array(dataX)
    Train_Y = np.array(dataY)

    return TrainX, Train_Y
# 用于生成训练数据，将输入数据按照给定的时间步数（look_back）进行切割，并构建成训练集的样本和目标。

def NormalizeMult(data):
    #normalize used for denormalization
    data = np.array(data)
    normalize = np.arange(2*data.shape[1],dtype='float64')

    normalize = normalize.reshape(data.shape[1],2)
    print(normalize.shape)
    for i in range(0,data.shape[1]):
        #Column i
        list = data[:,i]
        listlow,listhigh =  np.percentile(list, [0, 100])
        # print(i)
        normalize[i,0] = listlow
        normalize[i,1] = listhigh
        delta = listhigh - listlow
        if delta != 0:
            #Row j
            for j in range(0,data.shape[0]):
                data[j,i]  =  (data[j,i] - listlow)/delta
    return  data,normalize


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
                Time= data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature,  capacity,
                                voltage_measured, current_measured,
                                temperature_measured, current_load,
                                voltage_load,Time])

            capacity_data.append([counter + 1, ambient_temperature,  capacity])
            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                             columns=['cycle', 'ambient_temperature',
                                      'capacity', 'voltage_measured',
                                      'current_measured', 'temperature_measured',
                                      'current_load', 'voltage_load','Time'])

    capacity_data_df = pd.DataFrame(data=capacity_data,
                                    columns=['cycle', 'ambient_temperature',
                                             'capacity'])
    grouped_data = dataset_df.groupby(['cycle'])
    average_data = grouped_data[['voltage_measured', 'capacity','current_measured', 'temperature_measured',
                                 'current_load', 'voltage_load','Time']].mean().reset_index()

    # 随机保留一行并删除其余重复行
   # dataset_df = dataset_df.sample(frac=1)  # Shuffle the rows
   # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'])
   # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
   # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    return [ dataset_df, capacity_data_df]

from sklearn.preprocessing import MinMaxScaler

def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()

B0005,cap1= load_data('B0005')
B0006,cap= load_data('B0006')
B0007,cap= load_data('B0007')
B0018,cap= load_data('B0018')

# 提取等压降时间，（4.2-3.5） B0007
selected_columns = [0,2,3,8]
cvt=B0007.iloc[:, selected_columns]

cvt = pd.DataFrame(cvt)
c = cvt[(cvt['voltage_measured'] > 3.49) & (cvt['voltage_measured'] < 3.51)]
result_cvt = c.drop_duplicates(subset='cycle')
dyj = result_cvt.iloc[:, 3]

cvt5=B0005.iloc[:, selected_columns]

cvt5 = pd.DataFrame(cvt5)
c5 = cvt5[(cvt5['voltage_measured'] > 3.49) & (cvt5['voltage_measured'] < 3.51)]
result_cvt5 = c5.drop_duplicates(subset='cycle')
dyj5 = result_cvt5.iloc[:, 3]




# soh
target_labels = result_cvt.iloc[:, 1]
first_element = target_labels.iloc[0]
soh = (target_labels / first_element)
soh= soh.reset_index(drop=True)

target_labels5 = result_cvt5.iloc[:, 1]
first_element5 = target_labels5.iloc[0]
soh5 = (target_labels5 / first_element5)
soh5= soh5.reset_index(drop=True)



# 提取截止电压
selected_columns = [0,2,3,8]
dvt=B0007.iloc[:, selected_columns]
jie = pd.DataFrame(dvt)
result_dfj = jie.groupby('cycle').last().reset_index()
jiev=result_dfj.iloc[:, 2]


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

# 峰值温度
max_temp=result_df.iloc[:, 2]

#放电时间
selected_columns = [0,2,3,8]
cct=B0007.iloc[:, selected_columns]
cct = pd.DataFrame(cct)
cc = cct[(cct['voltage_measured'] < 4.200001) ]
c1 = cc.groupby('cycle').first().reset_index()
c1 = c1.iloc[:, 3]
c2 = cc.groupby('cycle').last().reset_index()
c2 = c2.iloc[:, 3]
cct=c2-c1



cct5=B0005.iloc[:, selected_columns]
cct5 = pd.DataFrame(cct5)
cc5 = cct5[(cct5['voltage_measured'] < 4.200001) ]
c15 = cc5.groupby('cycle').first().reset_index()
c15 = c15.iloc[:, 3]
c25 = cc5.groupby('cycle').last().reset_index()
c25 = c25.iloc[:, 3]
cct5=c25-c15




# 提取放电过程中电压转折的时间
selected_columns = [0,2,3,8]
zvt=B0007.iloc[:, selected_columns]
dfz = pd.DataFrame(zvt)
result_dfz = dfz.groupby('cycle').apply(lambda group: group[group['voltage_measured'].diff() < 0].iloc[-1]).reset_index(drop=True)
zhuan=result_dfz.iloc[:, 3]

zvt5=B0005.iloc[:, selected_columns]
dfz5 = pd.DataFrame(zvt5)
result_dfz5 = dfz5.groupby('cycle').apply(lambda group: group[group['voltage_measured'].diff() < 0].iloc[-1]).reset_index(drop=True)
zhuan5=result_dfz5.iloc[:, 3]




dyj = dyj.reset_index(drop=True)
max_temp = max_temp.reset_index(drop=True)
jiev = jiev.reset_index(drop=True)
maxt = maxt.reset_index(drop=True)
cct = cct.reset_index(drop=True)
zhuan = zhuan.reset_index(drop=True)

dyj5 = dyj5.reset_index(drop=True)
cct5 = cct5.reset_index(drop=True)
zhuan5 = zhuan5.reset_index(drop=True)

h1 = dyj.corr(soh)
print("等压降时间：", h1)
h2 = cct.corr(soh)
print("放电时间：", h2)
h3 = max_temp.corr(soh)
print("峰值温度：", h3)
h4 = jiev.corr(soh)
print("截止电压时间：", h4)
h5 = zhuan.corr(soh)
print("转折电压时间：", h5)


dyj= (dyj - np.min(dyj)) / (np.max(dyj) - np.min(dyj))
cct= (cct - np.min(cct)) / (np.max(cct) - np.min(cct))
max_temp= (max_temp - np.min(max_temp)) / (np.max(max_temp) - np.min(max_temp))
maxt= (maxt - np.min(maxt)) / (np.max(maxt) - np.min(maxt))
jiev= (jiev - np.min(jiev)) / (np.max(jiev) - np.min(jiev))
zhuan= (zhuan - np.min(zhuan)) / (np.max(zhuan) - np.min(zhuan))

dyj5= (dyj5 - np.min(dyj5)) / (np.max(dyj5) - np.min(dyj5))
cct5= (cct5 - np.min(cct5)) / (np.max(cct5) - np.min(cct5))
zhuan5= (zhuan5 - np.min(zhuan5)) / (np.max(zhuan5) - np.min(zhuan5))


import torch
import numpy as np
import torch
import torch.nn as nn
import numpy as np



dyj=dyj.to_numpy()
zhuan=zhuan.to_numpy()
cct=cct.to_numpy()

dyj5=dyj5.to_numpy()
zhuan5=zhuan5.to_numpy()
cct5=cct5.to_numpy()

features_np = np.stack([dyj, zhuan, cct], axis=0)  # (num_features, seq_length)
features_np5 = np.stack([dyj5, zhuan5, cct5], axis=0)  # (num_features, seq_length)
# Step 2: 转换为 PyTorch 张量，并添加 Batch 维度
features = torch.tensor(features_np, dtype=torch.float32).unsqueeze(0)  # (batch_size=1, num_features=3, seq_length=168)
features5 = torch.tensor(features_np5, dtype=torch.float32).unsqueeze(0)
# 定义 Attentional Feature Fusion 模块
class AttentionalFeatureFusion(nn.Module):
    def __init__(self, num_features, seq_length):
        super(AttentionalFeatureFusion, self).__init__()
        self.attention_fc = nn.Linear(seq_length, 1)  # 将每个特征序列映射到一个权重
        self.softmax = nn.Softmax(dim=1)  # 对特征维度进行 softmax 归一化

    def forward(self, x):
        # x: 输入特征 (batch_size, num_features, seq_length)
        attention_scores = self.attention_fc(x)  # (batch_size, num_features, 1)
        attention_weights = self.softmax(attention_scores.squeeze(-1))  # (batch_size, num_features)
        attention_weights = attention_weights.unsqueeze(-1)  # (batch_size, num_features, 1)
        weighted_features = x * attention_weights  # 加权特征 (batch_size, num_features, seq_length)
        fused_features = weighted_features.sum(dim=1)  # 融合特征 (batch_size, seq_length)
        return fused_features, attention_weights

# 初始化模块
aff_module = AttentionalFeatureFusion(num_features=3, seq_length=168)

# Step 3: 前向传播
fused_features, attention_weights = aff_module(features)
fused_features5, attention_weights5 = aff_module(features5)


# 如果需要查看权重和融合后的特征：
print("注意力权重:", attention_weights.squeeze(0).detach().numpy())  # 注意力权重 (3,)
print("融合后的特征:", fused_features.squeeze(0).detach().numpy())  # 融合后的序列 (168,)

fused_features_np = fused_features.squeeze(0).detach().numpy()
fused_features_np5 = fused_features5.squeeze(0).detach().numpy()

plt.rcParams['font.family'] = 'Times New Roman'
# 主图
'''
plt.figure(figsize=(8, 6))

plt.plot(dyj, label='H1', color='#BD7694', linewidth=2)
plt.plot(cct, label='H2', color='#7FABD0', linewidth=2)
plt.plot(zhuan, label='H3', color='#EE6F68', linewidth=2)
plt.plot(fused_features_np, label='Merge', color='#B5CD51', linewidth=2)
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()
'''
fuse = pd.Series(fused_features_np)
fuse5 = pd.Series(fused_features_np5)

pearson_corr7 = fuse.corr(soh)
print("fuse：", pearson_corr7)
pearson_corr5 = fuse5.corr(soh5)
print("fuse5：", pearson_corr5)


from torch.utils.data import DataLoader, TensorDataset

seq_length = 8  # 例如：10个时间步

# 函数：将一维Series转化为时间序列数据
def create_sequences(features, labels, seq_length):
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i:i + seq_length].values)  # 取seq_length长度的窗口
        y.append(labels[i + seq_length])            # 标签是序列最后一个点的值
    return np.array(X), np.array(y)

# 创建特征和标签对
dyj16, soh16 = create_sequences(fuse5, soh5, seq_length)
dyj15, soh15 = create_sequences(fuse, soh, seq_length)



# 将 NumPy 数组转换为 PyTorch 张量
trainx = torch.tensor(dyj15, dtype=torch.float32).unsqueeze(-1)  # 添加input_size维度
trainy = torch.tensor(soh15, dtype=torch.float32).unsqueeze(-1)  # 添加output_size维度

testx = torch.tensor(dyj16, dtype=torch.float32).unsqueeze(-1)  # 添加input_size维度
testy = torch.tensor(soh16, dtype=torch.float32).unsqueeze(-1)  # 添加output_size维度

# 创建 TensorDataset 和 DataLoader
dataset = TensorDataset(trainx, trainy)
datasettest = TensorDataset(testx, testy)
dataloader = DataLoader(dataset, batch_size=16)
test_loader = DataLoader(datasettest, batch_size=16)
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

# 损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 训练模型
for epoch in range(100):  # 设置训练轮数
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

from sklearn.metrics import mean_squared_error

# 计算测试集的均方误差 (MSE)
mse = mean_squared_error(soh16, predictions)
print(f"Test MSE: {mse}")

plt.figure(figsize=(8, 6))
plt.plot(predictions, '#EE2928', label='Prediction')
plt.plot(soh15, '#A55BA4', label='Actual')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))

rmse1=get_rmse(soh15,predictions)
mae1=get_mae(soh15,predictions)
ape1 = np.abs((soh15 -predictions) / soh15)
mape1 = np.mean(ape1) * 100
from sklearn.metrics import r2_score
r_squared1 = r2_score(soh15,predictions)

print('Test MAE: %.6f' % mae1)

import shap
# 使用TreeSHAP计算特征重要性
explainer = shap.Explainer(model, dyj15)
shap_values = explainer(dyj16)

# 全局特征重要性
shap.summary_plot(shap_values, dyj16)

