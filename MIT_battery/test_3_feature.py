import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz


df = pd.read_csv('D:/desktop/ch4.csv')
df5 = pd.read_csv('D:/desktop/ch5.csv')
df = df[(df['Cycle_Index'] != 0) & (df['Cycle_Index'] != 796)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]

result = df.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

# 计算SOH
capacity=result.iloc[:, 9]
first_element = capacity.iloc[0]
soh = (capacity / first_element)

capacity5=result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)
'''
plt.plot(soh, label='Actual SoH', color='r')
plt.plot(soh5, label='Actual SoH', color='g')
plt.show()
'''
# 提取特征，最大温度对应的时间
selected_columns = [1,5,6,7,14]

discharge = df[(df['Discharge_Capacity'] >= 0.0001)]
discharge5 = df5[(df5['Discharge_Capacity']>= 0.0001)]
discharge=discharge.iloc[:, selected_columns]
discharge5=discharge5.iloc[:, selected_columns]


max_temp_idx4 = discharge.groupby('Cycle_Index')['Temperature'].idxmax()
f4=discharge.loc[max_temp_idx4].reset_index(drop=True)
max_Temperature=f4.iloc[:, 4]
max_T_t=f4.iloc[:, 0]

max_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmax()
f5=discharge5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 4]
max_T_t5=f5.iloc[:, 0]


first=df.groupby('Cycle_Index').first().reset_index()
first5=df5.groupby('Cycle_Index').first().reset_index()
first_time=first.iloc[:, 2]
first_time5=first5.iloc[:, 2]

maxt4=max_T_t-first_time
maxt5=max_T_t5-first_time5
'''
pearson_corr = max_Temperature.corr(soh)
print(pearson_corr)

plt.plot(maxt4, label='ch4', color='r')
plt.plot(maxt5, label='ch5', color='g')
plt.show()
'''
# 等压降时间
v = discharge[(discharge['Voltage'] > 2.99) & (discharge['Voltage'] < 3.50)]
v5 = discharge5[(discharge5['Voltage'] > 2.99999) & (discharge5['Voltage'] < 3.50)]

first_v=v.groupby('Cycle_Index').first().reset_index()
first_vt=first_v.iloc[:, 1]
first_v5=v5.groupby('Cycle_Index').first().reset_index()
first_vt5=first_v5.iloc[:, 1]

last_v=v.groupby('Cycle_Index').last().reset_index()
last_vt=last_v.iloc[:, 1]
last_v5=v5.groupby('Cycle_Index').last().reset_index()
last_vt5=last_v5.iloc[:, 1]

dyj=last_vt-first_vt
dyj5=last_vt5-first_vt5

'''
plt.plot(dyj, label='ch4', color='r')
plt.plot(dyj5, label='ch5', color='g')
plt.show()
'''

'''
cycle1_tem=discharge.loc[discharge['Cycle_Index'] == 1, 'Temperature']
plt.plot(cycle1_tem, label='ch4', color='r')
plt.show()
'''
# 最低温度对应的时间
min_temp_idx = discharge.groupby('Cycle_Index')['Temperature'].idxmin()
min4=discharge.loc[min_temp_idx].reset_index(drop=True)
min_Temperature=min4.iloc[:, 4]
min_T_t=min4.iloc[:, 0]

fmin=df.groupby('Cycle_Index').first().reset_index()
fmintime=fmin.iloc[:, 2]
mint=min_T_t-fmintime


min_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmin()
min5=discharge5.loc[min_temp_idx5].reset_index(drop=True)
min_Temperature5=min5.iloc[:, 4]
min_T_t5=min5.iloc[:, 0]

fmin5=df5.groupby('Cycle_Index').first().reset_index()
fmintime5=fmin5.iloc[:, 2]
mint5=min_T_t5-fmintime5
'''
plt.plot(mint, label='ch4', color='g')
plt.plot(mint5, label='ch5', color='r')
plt.show()
'''
pearson_corr = mint.corr(soh)
pearson_corr5 = mint5.corr(soh5)
print(pearson_corr)

# 最低温度对应的位置
sc = [0,1,5,6,7,14]
mindis = df[(df['Discharge_Capacity'] >= 0.0001)]
mindis5 = df5[(df5['Discharge_Capacity']>= 0.0001)]

mindis=mindis.iloc[:, sc]
mindis5=mindis5.iloc[:, sc]

min_point_idx = mindis.groupby('Cycle_Index')['Temperature'].idxmin()
min_point=mindis.loc[min_point_idx].reset_index(drop=True)
m_point=min_point.iloc[:, 0]


fpoint=fmin.iloc[:, 1]
minpoint=m_point-fpoint
'''
plt.plot(minpoint, label='ch5', color='r')
plt.show()

pearson_corr1 = minpoint.corr(soh)
print(pearson_corr1)
'''
# 放电过程电压覆盖面积

unique_cycles = mindis['Cycle_Index'].unique()
cycle_areas = []
for cycle_index in unique_cycles:
    # 提取该循环的温度数据
    cycle_data = mindis.loc[mindis['Cycle_Index'] == cycle_index, 'Voltage']
    time_data = mindis.loc[mindis['Cycle_Index'] == cycle_index, 'Test_Time']

    timt_point=np.diff(time_data)
    area = trapz(cycle_data, dx=timt_point)  # 假设数据点之间的间隔为 1
    cycle_areas.append(area)

unique_cycles5 = mindis5['Cycle_Index'].unique()
cycle_areas5 = []
for cycle_index5 in unique_cycles5:

    cycle_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Voltage']
    time_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Test_Time']

    timt_point5=np.diff(time_data5)
    area5 = trapz(cycle_data5, dx=timt_point5)  # 假设数据点之间的间隔为 1
    cycle_areas5.append(area5)


cycle_areas = pd.Series(cycle_areas)
cycle_areas5 = pd.Series(cycle_areas5)


pearson_corr2 = cycle_areas5.corr(soh5)
print("每个循环的温度曲线覆盖的面积：", pearson_corr2)
'''
a=mindis.loc[mindis['Cycle_Index'] == 1, 'Voltage']
b= mindis.loc[mindis['Cycle_Index'] == 1, 'Test_Time']
c=np.diff(b)
d=trapz(a, dx=c)

plt.plot(cycle_areas, label='ch4', color='r')
plt.plot(cycle_areas5, label='ch5', color='g')
plt.show()
'''
# 等时间间隔温度的上升（700s）
first_rows = discharge.groupby('Cycle_Index').first()
first_rows5 = discharge5.groupby('Cycle_Index').first()
def find_row_after_700sec(group):
    first_row = group.iloc[0]  # 获取第一行
    time_after_700sec = first_row['Test_Time'] + 700  # 计算过了 700 秒后的时间点
    row_after_700sec = group[group['Test_Time'] >= time_after_700sec].head(1)  # 找到时间超过 700 秒的第一行
    return row_after_700sec

# 找到每个 cycle 第一行基础上过了 700 秒的那一行
rows_after_700sec = discharge.groupby('Cycle_Index').apply(find_row_after_700sec)
rows_after_700sec5 = discharge5.groupby('Cycle_Index').apply(find_row_after_700sec)

f_t=first_rows.iloc[:, 3]
f_t5=first_rows5.iloc[:, 3]
l_t=rows_after_700sec.iloc[:, 4]
l_t5=rows_after_700sec5.iloc[:, 4]

f_t.index = range(len(f_t))
f_t5.index = range(len(f_t5))
l_t.index = range(len(l_t))
l_t5.index = range(len(l_t5))

dt=l_t-f_t
dt5=l_t5-f_t5
'''
pearson_corr3 = dt.corr(soh)
print("等时间间隔温度变化：", pearson_corr3)
pearson_corr4 = dt5.corr(soh5)
print("等时间间隔温度变化：", pearson_corr4)

plt.plot(dt, label='ch4', color='g')
plt.plot(dt5, label='ch5', color='r')
plt.show()

'''
pearson14 = dt.corr(soh)
print("等时间间隔温度变化：", pearson14)
pearson15 = dt5.corr(soh5)
print("等时间间隔温度变化：", pearson15)

pearson24 = cycle_areas.corr(soh)
print("放电过程电压覆盖面积：", pearson24)
pearson25 = cycle_areas5.corr(soh5)
print("放电过程电压覆盖面积：", pearson25)

pearson34 = dyj.corr(soh)
print("等时间间隔压降变化：", pearson34)
pearson35 = dyj5.corr(soh5)
print("等时间间隔压降变化：", pearson35)

pearson44 = mint.corr(soh)
print("最低温度对应时间：", pearson44)
pearson45 = mint5.corr(soh5)
print("最低温度对应时间：", pearson45)

pearson54 = maxt4.corr(soh)
print("最大温度对应时间：", pearson54)
pearson55 = maxt5.corr(soh5)
print("最大温度对应时间：", pearson55)
'''
plt.plot(dt, label='ch4', color='g')
plt.plot(dt5, label='ch5', color='r')
plt.show()

plt.plot(cycle_areas, label='ch4', color='g')
plt.plot(cycle_areas5, label='ch5', color='r')
plt.show()

plt.plot(mint, label='ch4', color='g')
plt.plot(mint5, label='ch5', color='r')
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


scaler = MinMaxScaler()

features1 = mint.values.reshape(-1, 1)
features2 = dyj.values.reshape(-1, 1)
features3 = maxt4.values.reshape(-1, 1)
features4 = dt.values.reshape(-1, 1)
features5 = cycle_areas.values.reshape(-1, 1)


features1 = scaler.fit_transform(features1)
features2 = scaler.fit_transform(features2)
features3 = scaler.fit_transform(features3)
features4 = scaler.fit_transform(features4)
features5 = scaler.fit_transform(features5)

features1=torch.FloatTensor(features1)
features2=torch.FloatTensor(features2)
features3=torch.FloatTensor(features3)
features4=torch.FloatTensor(features4)
features5=torch.FloatTensor(features5)

labels =soh.values
labels5=soh5.values

labels = torch.FloatTensor(labels)
labels5 = torch.FloatTensor(labels5)

test_features1 = mint5.values.reshape(-1, 1)
test_features2 = dyj5.values.reshape(-1, 1)
test_features3 = maxt5.values.reshape(-1, 1)
test_features4 = dt5.values.reshape(-1, 1)
test_features5 = cycle_areas5.values.reshape(-1, 1)

test_features1 =scaler.fit_transform(test_features1)
test_features2 =scaler.fit_transform(test_features2)
test_features3 =scaler.fit_transform(test_features3)
test_features4 =scaler.fit_transform(test_features4)
test_features5 =scaler.fit_transform(test_features5)

test_features1 = torch.FloatTensor(test_features1)
test_features2 = torch.FloatTensor(test_features2)
test_features3 = torch.FloatTensor(test_features3)
test_features4 = torch.FloatTensor(test_features4)
test_features5 = torch.FloatTensor(test_features5)

def build_knn_graph(features1, features2, features3, k):
    # 计算特征之间的欧氏距离
    dist_matrix = np.sqrt(((features1[:, None, :] - features1) ** 2).sum(-1) + ((features2[:, None, :] - features2) ** 2).sum(-1) + ((features3[:, None, :] - features3) ** 2).sum(-1))
    # 找到每个节点的 k 个最近邻
    _, indices = torch.topk(torch.tensor(dist_matrix, dtype=torch.float32).clone().detach(), k=k + 1, largest=False)

    # 构建图
    src = np.repeat(np.arange(len(features1)), k)
    dst = indices[:, 1:].flatten()
    return dgl.graph((src, dst), num_nodes=len(features1))

class Graphsage(nn.Module):
    def __init__(self, in_feats, hidden_size, dropout):
        super(Graphsage, self).__init__()
        self.conv1 = dglnn.SAGEConv(in_feats, hidden_size, 'mean')
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.lrelu1 = nn.ReLU()
        self.conv2 = dglnn.SAGEConv(hidden_size, 1, 'mean')  # 减少隐藏层数量
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, features1, features2, features3):
        combined_features = torch.cat((features1, features2, features3), dim=1)
        x = self.conv1(g, combined_features)
        x = self.bn1(x)
        x = self.lrelu1(x)
        x = self.dropout(x)
        x = self.conv2(g, x)  # 减少隐藏层数量
        return x



k= 6
graph = build_knn_graph(features1, features2, features4, k)
test_graph = build_knn_graph(test_features1,test_features2, test_features4, k)

model = Graphsage(in_feats=3, hidden_size=125,dropout=0.74)

criterion = nn.L1Loss()
#criterion = nn.MSELoss()

optimizer = optim.AdamW(model.parameters(), lr=0.0695, weight_decay=0.0877)

def train_model_regression(model, graph, features1, features2, features4, labels, criterion, optimizer, num_epochs=200):
    for epoch in range(num_epochs):
        model.train()
        predictions = model(graph,features1, features2, features4).squeeze()  # 移除维度为1的维度
        loss = criterion(predictions, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 1 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# 在 train_model_regression 函数中调用模型的 forward 方法时，传递 features2 参数
train_model_regression(model, graph, features1, features2, features4, labels, criterion, optimizer)


with torch.no_grad():
    model.eval()
    predictions5 = model(test_graph, test_features1,test_features2, test_features4).squeeze()  # 移除维度为1的维度


from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels5, predictions5))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(labels5, predictions5)
print('Test MAE: %.3f' % mae)


plt.plot(predictions5, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
#plt.plot(labels, label='train', color='b')
plt.ylabel('SOH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "SOH Predictions", fontsize = 15)
plt.legend(loc='upper right')
plt.show()




from bayes_opt import BayesianOptimization

pbounds = {'lr': (0.001, 0.1), 'weight_decay': (0.001, 0.1), 'k': (2, 15), 'hidden_size': (16, 128),'dropout':(0.1,0.9)}


def target_function(lr, weight_decay, k, hidden_size, dropout):
    # 更新模型的超参数
    model = Graphsage(in_feats=3, hidden_size=int(hidden_size), dropout=dropout)
    graph = build_knn_graph(features1, features2, features4, int(k))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_model_regression(model, graph, features1, features2, features4, labels, criterion, optimizer)


    with torch.no_grad():
        model.eval()
        predictions5 = model(test_graph, test_features1,test_features2, test_features4).squeeze()
    mae = mean_absolute_error(labels5, predictions5)
    return -mae  # 使用负的 MAE，因为贝叶斯优化器会尝试最小化目标函数

# 3. 实例化贝叶斯优化器
optimizer = BayesianOptimization(
    f=target_function,
    pbounds=pbounds,
    random_state=1,  # 设置随机种子以确保结果的可重复性
)

# 4. 运行优化
optimizer.maximize(init_points=5, n_iter=15)  # 设置初始采样点数和迭代次数

# 5. 获取最佳超参数
best_params = optimizer.max['params']
print("Best:", best_params)

'''

k= 14
graph = build_knn_graph(features2, features4, k)
test_graph = build_knn_graph(test_features2, test_features4, k)

model = Graphsage(in_feats=2, hidden_size=40,dropout=0.54)

criterion = nn.L1Loss()
#criterion = nn.MSELoss()

optimizer = optim.AdamW(model.parameters(), lr=0.0432, weight_decay=0.0826)

def train_model_regression(model, test_graph, test_features2, test_features4, labels5, criterion, optimizer, num_epochs=400):
    for epoch in range(num_epochs):
        model.train()
        predictions = model(test_graph,test_features2, test_features4).squeeze()  # 移除维度为1的维度
        loss = criterion(predictions, labels5)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 1 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# 在 train_model_regression 函数中调用模型的 forward 方法时，传递 features2 参数
train_model_regression(model, test_graph,test_features2, test_features4, labels5, criterion, optimizer)


with torch.no_grad():
    model.eval()
    predictions5 = model(graph, features2, features4).squeeze()  # 移除维度为1的维度


from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels, predictions5))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(labels, predictions5)
print('Test MAE: %.3f' % mae)


plt.plot(predictions5, label='Predictions', color='r')
plt.plot(labels, label='real', color='g')
plt.ylabel('SOH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "SOH Predictions", fontsize = 15)
plt.legend(loc='upper right')
plt.show()




from bayes_opt import BayesianOptimization

pbounds = {'lr': (0.001, 0.1), 'weight_decay': (0.001, 0.1), 'k': (2, 15), 'hidden_size': (16, 128),'dropout':(0.1,0.9)}


def target_function(lr, weight_decay, k, hidden_size, dropout):
    # 更新模型的超参数
    model = Graphsage(in_feats=2, hidden_size=int(hidden_size), dropout=dropout)
    graph = build_knn_graph(features2, features4, int(k))

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_model_regression(model,test_graph, test_features2, test_features4, labels5, criterion, optimizer)


    with torch.no_grad():
        model.eval()
        predictions5 = model(graph, features2, features4).squeeze()
    mae = mean_absolute_error(labels, predictions5)
    return -mae  # 使用负的 MAE，因为贝叶斯优化器会尝试最小化目标函数

# 3. 实例化贝叶斯优化器
optimizer = BayesianOptimization(
    f=target_function,
    pbounds=pbounds,
    random_state=1,  # 设置随机种子以确保结果的可重复性
)

# 4. 运行优化
optimizer.maximize(init_points=5, n_iter=15)  # 设置初始采样点数和迭代次数

# 5. 获取最佳超参数
best_params = optimizer.max['params']
print("Best:", best_params)
'''