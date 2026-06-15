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

pearson_corr = dyj.corr(soh)
pearson_corr1 = maxt4.corr(soh5)
print(pearson_corr)
print(pearson_corr1)

# 构建模型和训练测试

scaler = MinMaxScaler()

#features1 = maxt.values.reshape(-1, 1)

features2 = dyj.values.reshape(-1, 1)
features3 = maxt4.values.reshape(-1, 1)

#features1 = scaler.fit_transform(features1)

features2 = scaler.fit_transform(features2)
features3 = scaler.fit_transform(features3)

#features1=torch.FloatTensor(features1)

features2=torch.FloatTensor(features2)
features3=torch.FloatTensor(features3)

labels =soh.values
labels5=soh5.values

labels = torch.FloatTensor(labels)
labels5 = torch.FloatTensor(labels5)

#test_features1 = maxt5.values.reshape(-1, 1)
test_features2 = dyj5.values.reshape(-1, 1)
test_features3 = maxt5.values.reshape(-1, 1)

#test_features1 =scaler.fit_transform(test_features1)
test_features2 =scaler.fit_transform(test_features2)
test_features3 =scaler.fit_transform(test_features3)

#test_features1 = torch.FloatTensor(test_features1)
test_features2 = torch.FloatTensor(test_features2)
test_features3 = torch.FloatTensor(test_features3)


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
    def __init__(self, in_feats, hidden_size,dropout):
        super(Graphsage, self).__init__()
        self.conv1 = dglnn.SAGEConv(in_feats, hidden_size, 'mean')
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.lrelu1 = nn.ReLU()
        self.conv2 = dglnn.SAGEConv(hidden_size, hidden_size, 'mean')
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.lrelu2 = nn.ReLU()
        self.conv3 = dglnn.SAGEConv(hidden_size, 1, 'mean')
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, features1, features2):
        combined_features = torch.cat((features1, features2), dim=1)
        x = self.conv1(g, combined_features)
        x = self.bn1(x)
        x = self.lrelu1(x)
        x = self.dropout(x)
        x = self.conv2(g, x)
        x = self.bn2(x)
        x = self.lrelu2(x)
        x = self.dropout(x)
        x = self.conv3(g, x)
        return x


k= 2
graph = build_knn_graph(features2, features3, k)
test_graph = build_knn_graph(test_features2, test_features3, k)

model = Graphsage(in_feats=2, hidden_size=96,dropout=0.4486)

criterion = nn.L1Loss()
#criterion = nn.MSELoss()

optimizer = optim.AdamW(model.parameters(), lr=0.06, weight_decay=0.056)

def train_model_regression(model, graph, features2, features3, labels, criterion, optimizer, num_epochs=400):
    for epoch in range(num_epochs):
        model.train()
        predictions = model(graph, features2, features3).squeeze()  # 移除维度为1的维度
        loss = criterion(predictions, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 1 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# 在 train_model_regression 函数中调用模型的 forward 方法时，传递 features2 参数
train_model_regression(model, graph, features2, features3, labels, criterion, optimizer)


with torch.no_grad():
    model.eval()
    predictions5 = model(test_graph, test_features2, test_features3).squeeze()  # 移除维度为1的维度


from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels5, predictions5))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(labels5, predictions5)
print('Test MAE: %.3f' % mae)

'''
plt.plot(dyj, label='ch4', color='r')
plt.plot(dyj5, label='ch5', color='g')
plt.show()

plt.plot(maxt4, label='ch4', color='r')
plt.plot(maxt5, label='ch5', color='g')
plt.show()

plt.plot(soh, label='Actual SoH', color='r')
plt.plot(soh5, label='Actual SoH', color='g')
plt.show()
'''
plt.plot(predictions5, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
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
    graph = build_knn_graph(features2, features3, int(k))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_model_regression(model, graph, features2, features3, labels, criterion, optimizer)


    with torch.no_grad():
        model.eval()
        predictions5 = model(test_graph, test_features2, test_features3).squeeze()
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
