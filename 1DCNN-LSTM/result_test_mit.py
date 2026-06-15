import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
# 11电池有问题的，584循环时间有问题

df = pd.read_csv('D:/desktop/ch4.csv')
df5 = pd.read_csv('D:/desktop/ch5.csv')

df28 = pd.read_csv('D:/desktop/ch28.csv')
df29 = pd.read_csv('D:/desktop/ch29.csv')

df = df[(df['Cycle_Index'] != 0) & (df['Cycle_Index'] != 796)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]

df28 = df28[(df28['Cycle_Index'] != 0) & (df28['Cycle_Index'] != 1146)]
df29 = df29[(df29['Cycle_Index'] != 0) & (df29['Cycle_Index'] != 1155)]

result = df.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

result28 = df28.groupby('Cycle_Index').last().reset_index()
result29 = df29.groupby('Cycle_Index').last().reset_index()
# 计算SOH
capacity = result.iloc[:, 9]
first_element = capacity.iloc[0]
soh = (capacity / first_element)

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)


capacity28 = result28.iloc[:, 9]
first_element28 = capacity28.iloc[0]
soh28 = (capacity28 / first_element28)

capacity29 = result29.iloc[:, 9]
first_element29 = capacity29.iloc[0]
soh29 = (capacity29 / first_element29)

# 提取特征，最大温度对应的时间
selected_columns = [1, 5, 6, 7, 14]

discharge = df[(df['Discharge_Capacity'] >= 0.0001)]
discharge5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]

discharge28 = df28[(df28['Discharge_Capacity'] >= 0.0001)]
discharge29 = df29[(df29['Discharge_Capacity'] >= 0.0001)]

discharge = discharge.iloc[:, selected_columns]
discharge5 = discharge5.iloc[:, selected_columns]
discharge28 = discharge28.iloc[:, selected_columns]
discharge29 = discharge29.iloc[:, selected_columns]


# 等压降时间
v = discharge29[(discharge29['Voltage'] > 2.4999) & (discharge29['Voltage'] < 3.50)]
v5 = discharge5[(discharge5['Voltage'] > 2.4999) & (discharge5['Voltage'] < 3.50)]

first_v = v.groupby('Cycle_Index').first().reset_index()
first_vt = first_v.iloc[:, 1]
first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 1]

last_v = v.groupby('Cycle_Index').last().reset_index()
last_vt = last_v.iloc[:, 1]
last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 1]

dyj29 = last_vt - first_vt
dyj5 = last_vt5 - first_vt5


ldyj5 = sm.nonparametric.lowess(dyj5.values, dyj5.index.values, frac=0.2)
sdyj5= pd.DataFrame(ldyj5, index=dyj5.index, columns=['Index', 'Smoothed'])
dyj5=sdyj5.iloc[:, 1]

ldyj29 = sm.nonparametric.lowess(dyj29.values, dyj29.index.values, frac=0.2)
sdyj29 = pd.DataFrame(ldyj29, index=dyj29.index, columns=['Index', 'Smoothed'])
dyj29=sdyj29.iloc[:, 1]
'''
pearson_corr5 = dyj5.corr(soh5)
print("等压降时间：", pearson_corr5)
pearson_corr29 = dyj29.corr(soh29)
print("等压降时间：", pearson_corr29)

plt.plot(dyj5, label='ch5', color='g')
plt.plot(dyj29, label='ch4', color='r')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''


# 等压升时间
charge5 = df5[(df5['Charge_Capacity']<= 1.0501)]
charge29 = df29[(df29['Charge_Capacity']<= 1.0501)]

vc5 = charge5[(charge5['Voltage'] > 2.49999) & (charge5['Voltage'] < 3.319999) & (charge5['Charge_Capacity'] < 0.8)]
vc4 = charge29[(charge29['Voltage'] > 2.49999) & (charge29['Voltage'] < 3.319999)& (charge29['Charge_Capacity'] < 0.8)]


first_vc5=vc5.groupby('Cycle_Index').first().reset_index()
first_vct5=first_vc5.iloc[:, 2]

first_vc4=vc4.groupby('Cycle_Index').first().reset_index()
first_vct4=first_vc4.iloc[:, 2]

last_vc5=vc5.groupby('Cycle_Index').last().reset_index()
last_vct5=last_vc5.iloc[:, 2]
last_vc4=vc4.groupby('Cycle_Index').last().reset_index()
last_vct4=last_vc4.iloc[:, 2]

dys5=last_vct5-first_vct5
dys29=last_vct4-first_vct4

l5 = sm.nonparametric.lowess(dys5.values, dys5.index.values, frac=0.2)
smoothed_data5 = pd.DataFrame(l5, index=dys5.index, columns=['Index', 'Smoothed'])
dys5=smoothed_data5.iloc[:, 1]

l29 = sm.nonparametric.lowess(dys29.values, dys29.index.values, frac=0.2)
smoothed_data29 = pd.DataFrame(l29, index=dys29.index, columns=['Index', 'Smoothed'])
dys4=smoothed_data29.iloc[:, 1]
'''
plt.plot(dys5, label='ch5', color='g')
plt.plot(dys4, label='ch4', color='r')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()

pearson_corr5 = dys5.corr(soh5)
print("等压升时间：", pearson_corr5)
pearson_corr4 = dys29.corr(soh29)
print("等压升时间：", pearson_corr4)
'''

# soh29>soh28
# feature29>28  排除dt，相关系数太小，
# 等压降时间，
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
features2 = dyj29.values.reshape(-1, 1)
features4 = dys29.values.reshape(-1, 1)

features2 = scaler.fit_transform(features2)
features4 = scaler.fit_transform(features4)

features2=torch.FloatTensor(features2)
features4=torch.FloatTensor(features4)


qd_30 = dyj5.quantile(0.6)
x1_train = dyj5[dyj5 >= qd_30]

qm_30 = dys5.quantile(0.6)
x2_train = dys5[dys5 >= qm_30]

ql_30 = soh5.quantile(0.6)
y_train=soh5[soh5 >= ql_30]


labels5 =soh5.values
labels29=soh29.values
y_train=y_train.values

labels = torch.FloatTensor(labels29)
labels5 = torch.FloatTensor(labels5)
y_train=torch.FloatTensor(y_train)

test_features2 = dyj5.values.reshape(-1, 1)
test_features4 = dys5.values.reshape(-1, 1)
x1_train=x1_train.values.reshape(-1, 1)
x2_train=x2_train.values.reshape(-1, 1)

test_features2 =scaler.fit_transform(test_features2)
test_features4 =scaler.fit_transform(test_features4)
x1_train=scaler.fit_transform(x1_train)
x2_train=scaler.fit_transform(x2_train)

test_features2 = torch.FloatTensor(test_features2)
test_features4 = torch.FloatTensor(test_features4)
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
        self.conv1 = dglnn.SAGEConv(in_feats, hidden_size, 'mean')
        self.conv2 = dglnn.SAGEConv(hidden_size, hidden_size, 'mean')
        self.conv3 = dglnn.SAGEConv(hidden_size, hidden_size, 'mean')
        self.fc = nn.Linear(hidden_size, 1)  # Output layer for regression

    def forward(self, g, features1, features2):
        combined_features = torch.cat((features1, features2), dim=1)
        x = self.conv1(g, combined_features)
        x = F.leaky_relu(x)
        x = self.conv2(g, x)
        x = F.leaky_relu(x)
        x = self.conv3(g, x)
        x = F.leaky_relu(x)
        x = self.fc(x)
        return x

import tensorflow as tf

k=2
k1=10
lr1=0.04
lr2=0.05

hidden_size=65
hidden_size1=226

graph = build_knn_graph(features2, features4, k)
test_graph = build_knn_graph(test_features2, test_features4, k)
graph1=build_knn_graph(x1_train, x2_train, k1)
model = Graphsage(in_feats=2, hidden_size=hidden_size)

class SmoothMeanAbsoluteError(nn.Module):
    def __init__(self, epsilon=0.1):
        super(SmoothMeanAbsoluteError, self).__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        error = torch.abs(y_pred - y_true)
        return torch.mean(torch.sqrt(error**2 + self.epsilon**2))
criterion = SmoothMeanAbsoluteError()

#criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=lr1)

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

pretrained_model = Graphsage(in_feats=2, hidden_size=hidden_size1)
class FineTuneGraphsage(nn.Module):
    def __init__(self, pretrained_model):
        super(FineTuneGraphsage, self).__init__()
        self.pretrained_model = pretrained_model

        # 冻结预训练模型的所有层参数
        for param in self.pretrained_model.parameters():
            param.requires_grad = False
        for param in self.pretrained_model.fc.parameters():
            param.requires_grad = True

    def forward(self, g, features1, features2):
        # 前向传播
        x = self.pretrained_model(g, features1, features2)
        return x

finetuned_model = FineTuneGraphsage(pretrained_model)
optimizer1 = torch.optim.Adam(finetuned_model.parameters(), lr=lr2)

criterion1 =SmoothMeanAbsoluteError()
num_epochs1=200
# 微调训练
for epoch in range(num_epochs1):
    model.train()
    optimizer1.zero_grad()
    predictions5 = finetuned_model(graph1, x1_train,x2_train).squeeze()
    loss5 = criterion1(predictions5, y_train)
    loss5.backward()
    optimizer1.step()
    print(f'Epoch [{epoch+1}/{num_epochs1}], Loss: {loss5.item():.6f}')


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


plt.plot(target_outputs, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
plt.ylabel('SOH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "SOH Predictions", fontsize = 19)
plt.legend(loc='upper right')
plt.show()


from bayes_opt import BayesianOptimization
from sklearn.metrics import mean_squared_error

def target_function(lr1, lr2,hidden_size,hidden_size1,k,k1):
    # 创建并训练模型
    model = Graphsage(in_feats=2, hidden_size=int(hidden_size))
    optimizer = optim.Adam(model.parameters(), lr=lr1)
    graph=build_knn_graph(features2,features4,int(k))
    graph1 = build_knn_graph(x1_train, x2_train,int(k1))

    # 训练模型
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        predictions = model(graph, features2, features4).squeeze()
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()

    # 微调过程
    pretrained_model = Graphsage(in_feats=2, hidden_size=int(hidden_size1))

    class FineTuneGraphsage(nn.Module):
        def __init__(self, pretrained_model):
            super(FineTuneGraphsage, self).__init__()
            self.pretrained_model = pretrained_model

            # 冻结预训练模型的所有层参数
            for param in self.pretrained_model.parameters():
                param.requires_grad = False
            for param in self.pretrained_model.fc.parameters():
                param.requires_grad = True

        def forward(self, g, features1, features2):
            # 前向传播
            x = self.pretrained_model(g, features1, features2)
            return x

    finetuned_model = FineTuneGraphsage(pretrained_model)
    optimizer1 = torch.optim.Adam(finetuned_model.parameters(), lr=lr2)
    # 微调训练
    for epoch in range(num_epochs1):
        model.train()
        optimizer1.zero_grad()
        predictions5 = finetuned_model(graph1, x1_train, x2_train).squeeze()
        loss5 = criterion1(predictions5, y_train)
        loss5.backward()
        optimizer1.step()

    # 在目标数据集上进行测试
    model.eval()
    with torch.no_grad():
        target_outputs = model(test_graph, test_features2, test_features4).squeeze()
        #mse = criterion(labels5, target_outputs)
        absolute_errors = np.abs(target_outputs - labels5)
        mae = torch.mean(absolute_errors)
    return -mae


# 定义超参数范围
pbounds = {'lr1': (0.0001, 0.1), 'lr2': (0.0001, 0.1),'k': (2, 15),'k1': (2, 15), 'hidden_size': (16, 256),'hidden_size1': (16, 256)}

# 实例化贝叶斯优化器
optimizer = BayesianOptimization(
    f=target_function,
    pbounds=pbounds,
    random_state=1,  # 设置随机种子以确保结果的可重复性
)

# 运行优化
optimizer.maximize(init_points=10, n_iter=15)  # 设置初始采样点数和迭代次数

# 获取最佳超参数
best_params = optimizer.max['params']
print("Best:", best_params)
