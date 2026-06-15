import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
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

df34 = pd.read_csv('D:/desktop/ch34.csv')
df42 = pd.read_csv('D:/desktop/ch42.csv')
df28 = pd.read_csv('D:/desktop/ch28.csv')
df5 = pd.read_csv('D:/desktop/ch41.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1284)]
df28 = df28[(df28['Cycle_Index'] != 0) & (df28['Cycle_Index'] != 1146)]

df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 2238)]


result28 = df28.groupby('Cycle_Index').last().reset_index()
result34 = df34.groupby('Cycle_Index').last().reset_index()
result42 = df42.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)


capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)

capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)

capacity28 = result28.iloc[:, 9]
first_element28 = capacity28.iloc[0]
soh28 = (capacity28 / first_element28)
#soh34.to_csv('D:/desktop/mitsoh34.csv', index=False)
#soh5.to_csv('D:/desktop/mitsoh5.csv', index=False)

'''
plt.plot(capacity5, label='ch34', color='g')
plt.plot(capacity42, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()

plt.plot(soh5, label='ch34', color='g')
plt.plot(soh42, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()
'''
# 等压降时间
discharge5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]
discharge42 = df42[(df42['Discharge_Capacity'] >= 0.0001)]
discharge34 = df34[(df34['Discharge_Capacity'] >= 0.0001)]
discharge28 = df28[(df28['Discharge_Capacity'] >= 0.0001)]
v28 = discharge28[(discharge28['Voltage'] > 2.39999) & (discharge28['Voltage'] < 3.520)]
v34 = discharge34[(discharge34['Voltage'] > 2.3999) & (discharge34['Voltage'] < 3.520)]
v42 = discharge42[(discharge42['Voltage'] > 2.3999) & (discharge42['Voltage'] < 3.520)]
v5 = discharge5[(discharge5['Voltage'] > 2.3999) & (discharge5['Voltage'] < 3.520)]

first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 2]
first_v28 = v28.groupby('Cycle_Index').first().reset_index()
first_vt28 = first_v28.iloc[:, 2]
first_v34 = v34.groupby('Cycle_Index').first().reset_index()
first_vt34 = first_v34.iloc[:, 2]
first_v42 = v42.groupby('Cycle_Index').first().reset_index()
first_vt42 = first_v42.iloc[:, 2]

last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 2]
last_v28 = v28.groupby('Cycle_Index').last().reset_index()
last_vt28 = last_v28.iloc[:, 2]
last_v34 = v34.groupby('Cycle_Index').last().reset_index()
last_vt34 = last_v34.iloc[:, 2]
last_v42 = v42.groupby('Cycle_Index').last().reset_index()
last_vt42 = last_v42.iloc[:, 2]

dyj28 = last_vt28 - first_vt28
dyj34 = last_vt34 - first_vt34
dyj42 = last_vt42 - first_vt42
dyj5 = last_vt5 - first_vt5

ldyj5 = sm.nonparametric.lowess(dyj5.values, dyj5.index.values, frac=0.2)
sdyj5= pd.DataFrame(ldyj5, index=dyj5.index, columns=['Index', 'Smoothed'])
dyj5=sdyj5.iloc[:, 1]

ldyj28 = sm.nonparametric.lowess(dyj28.values, dyj28.index.values, frac=0.2)
sdyj28 = pd.DataFrame(ldyj28, index=dyj28.index, columns=['Index', 'Smoothed'])
dyj28=sdyj28.iloc[:, 1]

ldyj42 = sm.nonparametric.lowess(dyj42.values, dyj42.index.values, frac=0.2)
sdyj42= pd.DataFrame(ldyj42, index=dyj42.index, columns=['Index', 'Smoothed'])
dyj42=sdyj42.iloc[:, 1]

ldyj34 = sm.nonparametric.lowess(dyj34.values, dyj34.index.values, frac=0.2)
sdyj34 = pd.DataFrame(ldyj34, index=dyj34.index, columns=['Index', 'Smoothed'])
dyj34=sdyj34.iloc[:, 1]
'''
plt.plot(dyj5, label='ch34', color='g')
plt.plot(dyj28, label='ch28', color='b')
plt.plot(dyj42, label='ch42', color='r')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''

# 等压升时间
charge5 = df5[(df5['Charge_Capacity']<= 1.03401)]
charge28 = df28[(df28['Charge_Capacity']<= 1.03401)]
charge34 = df34[(df34['Charge_Capacity']<= 1.03401)]
charge42 = df42[(df42['Charge_Capacity']<= 1.03401)]

vc5 = charge5[(charge5['Voltage'] > 2.49999) & (charge5['Voltage'] < 3.31999) & (charge5['Charge_Capacity'] < 0.8)]
vc28 = charge28[(charge28['Voltage'] > 2.4999) & (charge28['Voltage'] < 3.31999) & (charge28['Charge_Capacity'] < 0.8)]
vc34 = charge34[(charge34['Voltage'] > 2.4999) & (charge34['Voltage'] < 3.31999) & (charge34['Charge_Capacity'] < 0.8)]
vc42 = charge42[(charge42['Voltage'] > 2.4999) & (charge42['Voltage'] < 3.31999)& (charge42['Charge_Capacity'] < 0.8)]

first_vc5=vc5.groupby('Cycle_Index').first().reset_index()
first_vct5=first_vc5.iloc[:, 2]

first_vc28=vc28.groupby('Cycle_Index').first().reset_index()
first_vct28=first_vc28.iloc[:, 2]

first_vc34=vc34.groupby('Cycle_Index').first().reset_index()
first_vct34=first_vc34.iloc[:, 2]

first_vc4=vc42.groupby('Cycle_Index').first().reset_index()
first_vct42=first_vc4.iloc[:, 2]

last_vc5=vc5.groupby('Cycle_Index').last().reset_index()
last_vct5=last_vc5.iloc[:, 2]

last_vc28=vc28.groupby('Cycle_Index').last().reset_index()
last_vct28=last_vc28.iloc[:, 2]
last_vc34=vc34.groupby('Cycle_Index').last().reset_index()
last_vct34=last_vc34.iloc[:, 2]
last_vc42=vc42.groupby('Cycle_Index').last().reset_index()
last_vct42=last_vc42.iloc[:, 2]

dys28=last_vct28-first_vct28
dys34=last_vct34-first_vct34
dys42=last_vct42-first_vct42
dys5=last_vct5-first_vct5

l5 = sm.nonparametric.lowess(dys5.values, dys5.index.values, frac=0.2)
smoothed_data5 = pd.DataFrame(l5, index=dys5.index, columns=['Index', 'Smoothed'])
dys5=smoothed_data5.iloc[:, 1]

ldys28 = sm.nonparametric.lowess(dys28.values, dys28.index.values, frac=0.2)
sdys28 = pd.DataFrame(ldys28, index=dys28.index, columns=['Index', 'Smoothed'])
dys28=sdys28.iloc[:, 1]

l34 = sm.nonparametric.lowess(dys34.values, dys34.index.values, frac=0.2)
smoothed_data34 = pd.DataFrame(l34, index=dys34.index, columns=['Index', 'Smoothed'])
dys34=smoothed_data34.iloc[:, 1]

l42 = sm.nonparametric.lowess(dys42.values, dys42.index.values, frac=0.2)
smoothed_data42 = pd.DataFrame(l42, index=dys42.index, columns=['Index', 'Smoothed'])
dys42=smoothed_data42.iloc[:, 1]

'''
plt.plot(dys5, label='ch34', color='g')
plt.plot(dys42, label='ch34', color='r')
plt.plot(dys34, label='ch34', color='b')
plt.ylabel('time', fontsize = 14)
plt.xlabel('cycle', fontsize = 14)
plt.legend(loc='upper right')
plt.show()

pearson_corr42 = dys5.corr(soh5)
print("等压降时间：", pearson_corr42)
pearson_corr34 = dys42.corr(soh42)
print("等压降时间：", pearson_corr34)
pearson_corr281 = dyj28.corr(soh28)
print("等压降时间：", pearson_corr281)

pearson_corr28 = dys28.corr(soh28)
print("等压降时间：", pearson_corr28)
'''

# 划分训练集测试集
# >=是前百分之多少，<=是后百分之多少

X1 = dyj5[:600]
X11 = dyj5[600:]


X2 = dys5[:600]
X22 = dys5[600:]

Y1 =soh5[:600]
Y11 =soh5[600:]


scaler = MinMaxScaler()
features2 = dyj42.values.reshape(-1, 1)
features4 = dys42.values.reshape(-1, 1)

features2 = scaler.fit_transform(features2)
features4 = scaler.fit_transform(features4)

features2=torch.FloatTensor(features2)
features4=torch.FloatTensor(features4)

#Y1.to_csv('D:/desktop/mitsoh0.3.csv', index=False)
#Y11.to_csv('D:/desktop/mitsoh0.7.csv', index=False)
labels7 =soh42.values
#labels5=soh34.values
labels5=Y11.values
y_train=Y1.values

labels = torch.FloatTensor(labels7)
labels5 = torch.FloatTensor(labels5)
#Y1=torch.FloatTensor(Y1)
y_train=torch.FloatTensor(y_train)

#test_features2 = dyj34.values.reshape(-1, 1)
#test_features4 = dys34.values.reshape(-1, 1)

test_features2 = X11.values.reshape(-1, 1)
test_features4 = X22.values.reshape(-1, 1)

x1_train=X1.values.reshape(-1, 1)
x2_train=X2.values.reshape(-1, 1)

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
    _, indices = torch.topk(dist_matrix.clone().detach().float(), k=k + 1, largest=False)

    # 构建图
    src = np.repeat(np.arange(len(features1)), k)
    dst = indices[:, 1:].flatten()
    return dgl.graph((src, dst), num_nodes=len(features1))

class Graphsage(nn.Module):
    def __init__(self, in_feats, hidden_size):
        super(Graphsage, self).__init__()
        self.conv1 = dglnn.SAGEConv(in_feats, hidden_size, 'mean')
        self.conv2 = dglnn.SAGEConv(hidden_size, hidden_size, 'mean')
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, g, features1, features2):
        combined_features = torch.cat((features1, features2), dim=1)
        x = self.conv1(g, combined_features)
        x = F.relu(x)
        x = self.conv2(g, x)
        x = F.relu(x)
        x = self.fc(x)
        return x


k=3
k1=3

lr1=0.01
lr2=0.021

hidden_size=80
hidden_size1=120


graph = build_knn_graph(features2, features4, k)
test_graph = build_knn_graph(test_features2, test_features4, k)
graph1=build_knn_graph(x1_train, x2_train, k1)

model = Graphsage(in_feats=2, hidden_size=hidden_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=lr1)
num_epochs=100
# 第一个训练循环
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    predictions = model(graph, features2, features4).squeeze()
    loss = criterion(labels,predictions)
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')
def save_predictions_to_csv(predictions,filename):
    # 创建 DataFrame，将 target_outputs、rmse 和 mae 作为列添加进去
    df = pd.DataFrame({'Prediction': predictions})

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
save_predictions_to_csv(predictions.detach().cpu().numpy(),'D:/desktop/result/othermodel/ch41/train_pre.csv')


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

num_epochs1=100
# 微调训练
for epoch in range(num_epochs1):
    model.train()
    optimizer1.zero_grad()
    predictions5 = finetuned_model(graph1, x1_train,x2_train).squeeze()
    loss5 = criterion( y_train,predictions5)
    loss5.backward()
    optimizer1.step()
    print(f'Epoch [{epoch+1}/{num_epochs1}], Loss: {loss5.item():.6f}')
def save_predictions5_to_csv(predictions5,filename):
    # 创建 DataFrame，将 target_outputs、rmse 和 mae 作为列添加进去
    df = pd.DataFrame({'Prediction': predictions5})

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
save_predictions5_to_csv(predictions5.detach().cpu().numpy(),'D:/desktop/result/othermodel/ch41/finetune_pre.csv')


# 在目标数据集上进行测试
model.eval()
with torch.no_grad():
    target_outputs = model(test_graph, test_features2, test_features4).squeeze()
    target_loss = criterion(labels5,target_outputs)
    print(f'Target Test Loss: {target_loss.item():.6f}')

from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels5, target_outputs))
print('Test RMSE: %.6f' % rmse)
mae = mean_absolute_error(labels5,target_outputs)
print('Test MAE: %.6f' % mae)


ape1 = torch.abs((labels5 - target_outputs) / labels5)
# 计算 MAPE
mape1 = torch.mean(ape1) * 100
print('Test MAPE: %.6f' % mape1)


def save_predictions_to_csv(target_outputs, rmse, mae,lr1,lr2,hidden_size,hidden_size1,k,k1,filename):
    # 创建 DataFrame，将 target_outputs、rmse 和 mae 作为列添加进去
    df = pd.DataFrame({'Prediction': target_outputs, 'RMSE': rmse, 'MAE': mae,'lr1':lr1,'lr2':lr2,
                       'h1':hidden_size,'h2':hidden_size1,'k':k,'k1':k1})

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
save_predictions_to_csv(target_outputs.detach().cpu().numpy(),  rmse, mae,lr1,lr2,hidden_size,hidden_size1,k,k1 ,'D:/desktop/result/othermodel/ch41/test_pre.csv')
'''
plt.plot(target_outputs, label='Predictions', color='r')
plt.plot(labels5, label='real', color='g')
plt.ylabel('SOH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "SOH Predictions", fontsize = 19)
plt.legend(loc='upper right')
plt.show()
'''


'''
plt.plot(labels, label='tr', color='k')
line_1, = plt.plot(y_train, color='red', label='real_')
line_2, = plt.plot(np.arange(len(y_train), len(y_train) + len(labels5)), labels5, color='blue', label='real')
start_x_prediction_test = len(y_train)
end_x_prediction_test = start_x_prediction_test + len(target_outputs)
line_3, = plt.plot(np.arange(start_x_prediction_test, end_x_prediction_test), target_outputs, color='green', label='pre')
plt.xlabel('Discharge cycle', fontsize=22, fontname='Times New Roman')
plt.ylabel('SOH', fontsize=22, fontname='Times New Roman')
plt.legend(loc='upper right')
plt.show()
'''

'''
from bayes_opt import BayesianOptimization
from sklearn.metrics import mean_squared_error

def target_function(lr1,lr2):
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
        #loss = criterion(predictions,labels)
        loss = criterion(labels,predictions )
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
        #loss5 = criterion(predictions5,y_train)
        loss5 = criterion(y_train,predictions5)
        loss5.backward()
        optimizer1.step()

    # 在目标数据集上进行测试
    model.eval()
    with torch.no_grad():
        target_outputs1 = model(test_graph, test_features2, test_features4).squeeze()
        mse = criterion(labels5, target_outputs1)
        #mae = mean_absolute_error(labels5, target_outputs1)
        #rmse = np.sqrt(mse)
    return -mse


# 定义超参数范围
pbounds = {'lr1': (0.01, 0.081),'lr2': (0.01, 0.081)
          }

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
'''