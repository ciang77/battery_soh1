import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
# 11电池有问题的，584循环时间有问题
plt.rcParams['font.family'] = 'Times New Roman'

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
soh4 = (capacity / first_element)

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
v4 = discharge[(discharge['Voltage'] > 2.4999) & (discharge['Voltage'] < 3.50)]

first_v = v.groupby('Cycle_Index').first().reset_index()
first_vt = first_v.iloc[:, 1]
first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 1]
first_v4 = v4.groupby('Cycle_Index').first().reset_index()
first_vt4 = first_v4.iloc[:, 1]

last_v = v.groupby('Cycle_Index').last().reset_index()
last_vt = last_v.iloc[:, 1]
last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 1]
last_v4 = v4.groupby('Cycle_Index').last().reset_index()
last_vt4 = last_v4.iloc[:, 1]

dyj29 = last_vt - first_vt
dyj5 = last_vt5 - first_vt5
dyj4 = last_vt4 - first_vt4


lowess5 = sm.nonparametric.lowess(dyj5.values, dyj5.index.values, frac=0.2)
smoothed_data5 = pd.DataFrame(lowess5, index=dyj5.index, columns=['Index', 'Smoothed'])
dyj5=smoothed_data5.iloc[:, 1]

lowess29 = sm.nonparametric.lowess(dyj29.values, dyj29.index.values, frac=0.2)
smoothed_data29 = pd.DataFrame(lowess29, index=dyj29.index, columns=['Index', 'Smoothed'])
dyj29=smoothed_data29.iloc[:, 1]

lowess4 = sm.nonparametric.lowess(dyj4.values, dyj4.index.values, frac=0.2)
smoothed_data4 = pd.DataFrame(lowess4, index=dyj4.index, columns=['Index', 'Smoothed'])
dyj4=smoothed_data4.iloc[:, 1]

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
charge4 = df[(df['Charge_Capacity']<= 1.0501)]
charge5 = df5[(df5['Charge_Capacity']<= 1.0501)]
charge29 = df29[(df29['Charge_Capacity']<= 1.0501)]

vc5 = charge5[(charge5['Voltage'] > 2.49999) & (charge5['Voltage'] < 3.319999) & (charge5['Charge_Capacity'] < 0.8)]
vc29 = charge29[(charge29['Voltage'] > 2.49999) & (charge29['Voltage'] < 3.319999)& (charge29['Charge_Capacity'] < 0.8)]
vc4 = charge4[(charge4['Voltage'] > 2.49999) & (charge4['Voltage'] < 3.319999)& (charge4['Charge_Capacity'] < 0.8)]


first_vc5=vc5.groupby('Cycle_Index').first().reset_index()
first_vct5=first_vc5.iloc[:, 2]

first_vc29=vc29.groupby('Cycle_Index').first().reset_index()
first_vct29=first_vc29.iloc[:, 2]

first_vc4=vc4.groupby('Cycle_Index').first().reset_index()
first_vct4=first_vc4.iloc[:, 2]

last_vc5=vc5.groupby('Cycle_Index').last().reset_index()
last_vct5=last_vc5.iloc[:, 2]
last_vc29=vc29.groupby('Cycle_Index').last().reset_index()
last_vct29=last_vc29.iloc[:, 2]

last_vc4=vc4.groupby('Cycle_Index').last().reset_index()
last_vct4=last_vc4.iloc[:, 2]

dys5=last_vct5-first_vct5
dys29=last_vct29-first_vct29
dys4=last_vct4-first_vct4

ldys5 = sm.nonparametric.lowess(dys5.values, dys5.index.values, frac=0.2)
sdys5 = pd.DataFrame(ldys5, index=dys5.index, columns=['Index', 'Smoothed'])
dys5=sdys5.iloc[:, 1]

ldys4 = sm.nonparametric.lowess(dys4.values, dys4.index.values, frac=0.2)
sdys4 = pd.DataFrame(ldys4, index=dys4.index, columns=['Index', 'Smoothed'])
dys4=sdys4.iloc[:, 1]

ldys29 = sm.nonparametric.lowess(dys29.values, dys29.index.values, frac=0.2)
sdys29 = pd.DataFrame(ldys29, index=dys29.index, columns=['Index', 'Smoothed'])
dys29=sdys29.iloc[:, 1]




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


from sklearn.model_selection import train_test_split


train_percentage = 0.5
test_percentage = 1 - train_percentage

# 使用 train_test_split 方法进行随机划分，分别对两个特征和一个标签进行划分
x1_train, x1_test, x2_train, x2_test, y_train, y_test = train_test_split(dyj4, dys4, soh4, test_size=test_percentage, random_state=42)


'''
plt.plot(dys5, label='ch5', color='g')
plt.plot(dys4, label='ch4', color='r')
plt.plot(dys29, label='ch29', color='b')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()

plt.plot(dyj5, label='ch5', color='g')
plt.plot(dyj4, label='ch4', color='r')
plt.plot(dyj29, label='ch29', color='b')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
plt.plot(soh5, label='ch5', color='g')
plt.plot(soh4, label='ch4', color='r')
plt.plot(soh29, label='ch29', color='b')

plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''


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

k= 12
graph = build_knn_graph(features2, features4, k)
test_graph = build_knn_graph(test_features2, test_features4, k)
graph_train=build_knn_graph(x1_train, x2_train, k)

model = Graphsage(in_feats=2, hidden_size=111)

#criterion = nn.L1Loss()
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.008)


num_epochs=400
# 在源数据集上进行预训练

for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    predictions = model(graph, features2, features4).squeeze()  # 移除维度为1的维度
    loss = criterion(predictions, labels)
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')

# 保存模型参数
torch.save(model.state_dict(), 'model_params.pth')

# 加载模型参数
model.load_state_dict(torch.load('model_params.pth'))

# 第二个训练循环
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    predictions5 = model(graph_train, x1_train,x2_train).squeeze()
    loss5 = criterion(predictions5, y_train)
    loss5.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss5.item():.6f}')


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

import os
import pandas as pd

def save_predictions_to_csv(target_outputs, rmse, mae, filename):
    # 创建 DataFrame，将 target_outputs、rmse 和 mae 作为列添加进去
    df = pd.DataFrame({'Prediction': target_outputs, 'RMSE': rmse, 'MAE': mae})

    # 检查文件是否存在
    if os.path.exists(filename):
        # 获取文件名和路径的组成部分
        path, ext = os.path.splitext(filename)
        dir_name, file_name = os.path.split(path)

        # 构建新的文件名，添加后缀 '_1' 表示第一次保存的数据，'_2' 表示第二次保存的数据，以此类推
        i = 1
        new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")
        while os.path.exists(new_filename):
            i += 1
            new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")

        # 保存到新的文件中
        df.to_csv(new_filename, index=False)
    else:
        # 如果文件不存在，则创建一个新文件并保存数据
        df.to_csv(filename, index=False)
# 保存测试预测结果
save_predictions_to_csv(target_outputs.detach().cpu().numpy(),  rmse, mae, 'D:/desktop/graph/MIT/29_4_pre_5_ts.csv')

plt.plot(target_outputs, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
#plt.plot(labels, label='train_label', color='b')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

from bayes_opt import BayesianOptimization
pbounds = {'lr': (0.001, 0.1), 'weight_decay': (0.001, 0.1), 'k': (2, 15), 'hidden_size': (16, 128)}
def target_function(lr, weight_decay, k, hidden_size):
    # 更新模型的超参数
    model = Graphsage(in_feats=2, hidden_size=int(hidden_size))
    graph = build_knn_graph(features2, features4, int(k))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        predictions = model(graph, features2, features4).squeeze()  # 移除维度为1的维度
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')

    # 保存模型参数
    torch.save(model.state_dict(), 'model_params.pth')

    # 加载模型参数
    model.load_state_dict(torch.load('model_params.pth'))

    # 第二个训练循环
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        predictions5 = model(graph_train, x1_train, x2_train).squeeze()
        loss5 = criterion(predictions5, y_train)
        loss5.backward()
        optimizer.step()
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss5.item():.6f}')

    # 在目标数据集上进行测试
    model.eval()
    with torch.no_grad():
        target_outputs = model(test_graph, test_features2, test_features4).squeeze()
        target_loss = criterion(target_outputs, labels5)
        mse = mean_squared_error(labels5, target_outputs)
        print(f'Target Test Loss: {target_loss.item():.6f}')

    return -mse  # 使用负的目标测试损失，因为贝叶斯优化器会尝试最小化目标函数

# 实例化贝叶斯优化器
optimizer = BayesianOptimization(
    f=target_function,
    pbounds=pbounds,
    random_state=1,  # 设置随机种子以确保结果的可重复性
)

# 运行优化
optimizer.maximize(init_points=5, n_iter=15)  # 设置初始采样点数和迭代次数

# 获取最佳超参数
best_params = optimizer.max['params']
print("Best:", best_params)

