import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import time
from scipy.integrate import trapz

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
v = discharge[(discharge['Voltage'] > 2.99) & (discharge['Voltage'] < 3.50)]
v5 = discharge5[(discharge5['Voltage'] > 2.99999) & (discharge5['Voltage'] < 3.50)]
v28 = discharge28[(discharge28['Voltage'] > 2.49999) & (discharge28['Voltage'] < 3.50)]
v29 = discharge29[(discharge29['Voltage'] > 2.49999) & (discharge29['Voltage'] < 3.50)]

first_v = v.groupby('Cycle_Index').first().reset_index()
first_vt = first_v.iloc[:, 1]
first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 1]

first_v28 = v28.groupby('Cycle_Index').first().reset_index()
first_vt28 = first_v28.iloc[:, 1]
first_v29 = v29.groupby('Cycle_Index').first().reset_index()
first_vt29 = first_v29.iloc[:, 1]

last_v = v.groupby('Cycle_Index').last().reset_index()
last_vt = last_v.iloc[:, 1]
last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 1]

last_v28 = v28.groupby('Cycle_Index').last().reset_index()
last_vt28 = last_v28.iloc[:, 1]
last_v29 = v29.groupby('Cycle_Index').last().reset_index()
last_vt29 = last_v29.iloc[:, 1]

dyj = last_vt - first_vt
dyj5 = last_vt5 - first_vt5
dyj28 = last_vt28 - first_vt28
dyj29 = last_vt29 - first_vt29

'''
plt.plot(dyj5, label='ch5', color='r')
plt.plot(dyj29, label='ch29', color='g')
plt.show()
'''

pearson_corr55 = dyj5.corr(soh5)
print("等压降时间：", pearson_corr55)
pearson_corr55 = dyj29.corr(soh29)
print("等压降时间：", pearson_corr55)

# 等压升时间
charge5 = df5[(df5['Charge_Capacity']<= 1.0501)]
charge29 = df29[(df29['Charge_Capacity']<= 1.0501)]
vc5 = charge5[(charge5['Voltage'] > 2.79999) & (charge5['Voltage'] < 3.539999) & (charge5['Charge_Capacity'] < 0.8)]
vc29 = charge29[(charge29['Voltage'] > 2.79999) & (charge29['Voltage'] < 3.539999)& (charge29['Charge_Capacity'] < 0.8)]


first_vc5=vc5.groupby('Cycle_Index').first().reset_index()
first_vct5=first_vc5.iloc[:, 2]
first_vc29=vc29.groupby('Cycle_Index').first().reset_index()
first_vct29=first_vc29.iloc[:, 2]

last_vc5=vc5.groupby('Cycle_Index').last().reset_index()
last_vct5=last_vc5.iloc[:, 2]
last_vc29=vc29.groupby('Cycle_Index').last().reset_index()
last_vct29=last_vc29.iloc[:, 2]

dys5=last_vct5-first_vct5
dys29=last_vct29-first_vct29


'''
pearson_corr5 = dys5.corr(soh5)
print("等压升时间", pearson_corr5)
pearson_corr29 = dys29.corr(soh29)
print("等压升时间：", pearson_corr29)

plt.plot(dys5, label='ch5', color='g')
plt.plot(dys29, label='ch29', color='r')
plt.show()

plt.plot(soh5, label='ch5', color='g')
plt.plot(soh29, label='ch29', color='r')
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

features2 = dyj29.values.reshape(-1, 1)
features4 = dys29.values.reshape(-1, 1)

features2 = scaler.fit_transform(features2)

features4 = scaler.fit_transform(features4)



features2=torch.FloatTensor(features2)

features4=torch.FloatTensor(features4)


labels28 =soh5.values
labels29=soh29.values

labels = torch.FloatTensor(labels29)
labels5 = torch.FloatTensor(labels28)
test_features2 = dyj5.values.reshape(-1, 1)
test_features4 = dys5.values.reshape(-1, 1)
test_features2 =scaler.fit_transform(test_features2)
test_features4 =scaler.fit_transform(test_features4)
test_features2 = torch.FloatTensor(test_features2)
test_features4 = torch.FloatTensor(test_features4)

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
model = Graphsage(in_feats=2, hidden_size=30)

#criterion = nn.L1Loss()
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.049, weight_decay=0.085)


def train_model_regression(model, graph, features2, features4, labels, criterion, optimizer, num_epochs=400):
    predictions_list = []
    for epoch in range(num_epochs):
        model.train()
        predictions = model(graph, features2, features4).squeeze()  # 移除维度为1的维度
        loss = criterion(predictions, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        predictions_list.append(predictions.detach().cpu().numpy())
        if (epoch + 1) % 1 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.6f}')

    # 返回最后一个epoch的预测值
    last_epoch_predictions = predictions_list[-1]
    return last_epoch_predictions


# 在 train_model_regression 函数中调用模型的 forward 方法时，传递 features2 参数
predictions=train_model_regression(model, graph, features2, features4, labels, criterion, optimizer)
predictions=pd.Series(predictions)

with torch.no_grad():
    model.eval()
    predictions5 = model(test_graph, test_features2, test_features4).squeeze()  # 移除维度为1的维度

from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels5, predictions5))
print('Test RMSE: %.6f' % rmse)
mae = mean_absolute_error(labels5, predictions5)
print('Test MAE: %.6f' % mae)

rmse_train = np.sqrt(mean_squared_error(labels, predictions))
print('Test RMSE: %.6f' % rmse)
mae_train = mean_absolute_error(labels, predictions)
print('Test MAE: %.6f' % mae)

def save_predictions_to_csv(predictions, rmse, mae, filename):
    df = pd.DataFrame({'Prediction': predictions})
    # 保存到CSV
    df.to_csv(filename, index=False)
    with open(filename, 'a') as f:
        f.write('\n')  # 添加一个空行
        f.write(f'Test RMSE: {rmse:.6f}\n')
        f.write(f'Test MAE: {mae:.6f}\n')

# 假设predictions5是测试集的预测结果，而predictions_train是训练集的预测结果
# 保存测试集预测结果到CSV文件
timestamp_test = int(time.time())
filename_test = f'D:/desktop/28_5/predictions_test_{timestamp_test}.csv'
save_predictions_to_csv(predictions5, rmse, mae, filename_test)

# 保存训练集预测结果到CSV文件
timestamp_train = int(time.time())
filename_train = f'D:/desktop/28_5/predictions_train_{timestamp_train}.csv'
save_predictions_to_csv(predictions,rmse_train,mae_train, filename_train)


plt.plot(predictions, label='train_Predictions', color='r')
plt.plot(labels, label='train_real', color='g')
plt.ylabel('SOH', fontsize = 19)
plt.xlabel('cycle', fontsize = 19)
plt.title( "SOH Predictions", fontsize = 19)
plt.legend(loc='upper right')
plt.show()

plt.plot(predictions5, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
plt.ylabel('SOH', fontsize = 19)
plt.xlabel('cycle', fontsize = 19)
plt.title( "SOH Predictions", fontsize = 19)
plt.legend(loc='upper right')
plt.show()



from bayes_opt import BayesianOptimization
pbounds = {'lr': (0.001, 0.1), 'weight_decay': (0.001, 0.1), 'k': (2, 15), 'hidden_size': (16, 128)}
def target_function(lr, weight_decay, k, hidden_size):
    # 更新模型的超参数
    model = Graphsage(in_feats=2, hidden_size=int(hidden_size))
    graph = build_knn_graph(features2, features4, int(k))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_model_regression(model, graph, features2, features4, labels, criterion, optimizer)


    with torch.no_grad():
        model.eval()
        predictions5 = model(test_graph, test_features2, test_features4).squeeze()
    #mae = mean_absolute_error(labels5, predictions5)
    mse = mean_squared_error(labels5, predictions5)

    return -mse  # 使用负的 MAE，因为贝叶斯优化器会尝试最小化目标函数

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
