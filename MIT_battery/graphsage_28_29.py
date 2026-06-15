import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
from scipy.stats import boxcox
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
'''
plt.plot(soh28, label='Actual SoH28', color='r')
plt.plot(soh29, label='Actual SoH29', color='g')
plt.show()
'''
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

max_temp_idx4 = discharge.groupby('Cycle_Index')['Temperature'].idxmax()
f4 = discharge.loc[max_temp_idx4].reset_index(drop=True)
max_Temperature = f4.iloc[:, 4]
max_T_t = f4.iloc[:, 0]

max_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmax()
f5 = discharge5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5 = f5.iloc[:, 4]
max_T_t5 = f5.iloc[:, 0]

max_temp_idx28 = discharge28.groupby('Cycle_Index')['Temperature'].idxmax()
f28 = discharge28.loc[max_temp_idx28].reset_index(drop=True)
max_Temperature28 = f28.iloc[:, 4]
max_T_t28 = f28.iloc[:, 0]

max_temp_idx29 = discharge29.groupby('Cycle_Index')['Temperature'].idxmax()
f29 = discharge29.loc[max_temp_idx29].reset_index(drop=True)
max_Temperature29 = f29.iloc[:, 4]
max_T_t29 = f29.iloc[:, 0]

first = df.groupby('Cycle_Index').first().reset_index()
first5 = df5.groupby('Cycle_Index').first().reset_index()
first28 = df28.groupby('Cycle_Index').first().reset_index()
first29 = df29.groupby('Cycle_Index').first().reset_index()

first_time = first.iloc[:, 2]
first_time5 = first5.iloc[:, 2]
first_time28 = first28.iloc[:, 2]
first_time29 = first29.iloc[:, 2]

maxt4 = max_T_t - first_time
maxt5 = max_T_t5 - first_time5
maxt28 = max_T_t28 - first_time28
maxt29 = max_T_t29 - first_time29

pearson_corr = maxt28.corr(soh28)
print(pearson_corr)
'''
plt.plot(maxt28, label='ch4', color='b')
plt.plot(maxt29, label='ch5', color='g')
plt.show()
'''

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
plt.plot(dyj28, label='ch4', color='r')
plt.plot(dyj29, label='ch5', color='g')
plt.show()
'''

# 最低温度对应的时间
min_temp_idx = discharge.groupby('Cycle_Index')['Temperature'].idxmin()
min4 = discharge.loc[min_temp_idx].reset_index(drop=True)
min_Temperature = min4.iloc[:, 4]
min_T_t = min4.iloc[:, 0]

fmin = df.groupby('Cycle_Index').first().reset_index()
fmintime = fmin.iloc[:, 2]
mint = min_T_t - fmintime

min_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmin()
min5 = discharge5.loc[min_temp_idx5].reset_index(drop=True)
min_Temperature5 = min5.iloc[:, 4]
min_T_t5 = min5.iloc[:, 0]

fmin5 = df5.groupby('Cycle_Index').first().reset_index()
fmintime5 = fmin5.iloc[:, 2]
mint5 = min_T_t5 - fmintime5

min_temp_idx28 = discharge28.groupby('Cycle_Index')['Temperature'].idxmin()
min28 = discharge28.loc[min_temp_idx28].reset_index(drop=True)
min_Temperature28 = min28.iloc[:, 4]
min_T_t28 = min28.iloc[:, 0]

fmin28 = df28.groupby('Cycle_Index').first().reset_index()
fmintime28 = fmin28.iloc[:, 2]
mint28 = min_T_t28 - fmintime28

min_temp_idx29 = discharge29.groupby('Cycle_Index')['Temperature'].idxmin()
min29 = discharge29.loc[min_temp_idx29].reset_index(drop=True)
min_Temperature29 = min29.iloc[:, 4]
min_T_t29 = min29.iloc[:, 0]

fmin29 = df29.groupby('Cycle_Index').first().reset_index()
fmintime29 = fmin29.iloc[:, 2]
mint29 = min_T_t29 - fmintime29
'''
plt.plot(mint28, label='ch4', color='g')
plt.plot(mint29, label='ch5', color='r')
plt.show()

pearson_corr = mint.corr(soh)
pearson_corr5 = mint5.corr(soh5)
print(pearson_corr)
'''

# 最低温度对应的位置
sc = [0, 1, 5, 6, 7, 14]
mindis = df[(df['Discharge_Capacity'] >= 0.0001)]
mindis5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]
mindis28 = df28[(df28['Discharge_Capacity'] >= 0.0001)]
mindis29 = df29[(df29['Discharge_Capacity'] >= 0.0001)]

mindis = mindis.iloc[:, sc]
mindis5 = mindis5.iloc[:, sc]
mindis28 = mindis28.iloc[:, sc]
mindis29 = mindis29.iloc[:, sc]

min_point_idx28 = mindis28.groupby('Cycle_Index')['Temperature'].idxmin()
min_point28 = mindis28.loc[min_point_idx28].reset_index(drop=True)
m_point28 = min_point28.iloc[:, 0]

fpoint28 = fmin28.iloc[:, 1]
minpoint28 = m_point28 - fpoint28

min_point_idx29 = mindis29.groupby('Cycle_Index')['Temperature'].idxmin()
min_point29 = mindis29.loc[min_point_idx29].reset_index(drop=True)
m_point29 = min_point29.iloc[:, 0]

fpoint29 = fmin29.iloc[:, 1]
minpoint29 = m_point29 - fpoint29

'''
plt.plot(minpoint28, label='ch5', color='r')
plt.plot(minpoint29, label='ch5', color='g')
plt.show()

pearson_corr1 = minpoint28.corr(soh28)
print(pearson_corr1)
'''
# 放电过程电压覆盖面积

unique_cycles = mindis['Cycle_Index'].unique()
cycle_areas = []
for cycle_index in unique_cycles:
    # 提取该循环的温度数据
    cycle_data = mindis.loc[mindis['Cycle_Index'] == cycle_index, 'Voltage']
    time_data = mindis.loc[mindis['Cycle_Index'] == cycle_index, 'Test_Time']

    timt_point = np.diff(time_data)
    area = trapz(cycle_data, dx=timt_point)  # 假设数据点之间的间隔为 1
    cycle_areas.append(area)

unique_cycles5 = mindis5['Cycle_Index'].unique()
cycle_areas5 = []
for cycle_index5 in unique_cycles5:
    # 提取该循环的温度数据
    cycle_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Voltage']
    time_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Test_Time']

    timt_point5 = np.diff(time_data5)
    area5 = trapz(cycle_data5, dx=timt_point5)  # 假设数据点之间的间隔为 1
    cycle_areas5.append(area5)

unique_cycles5 = mindis5['Cycle_Index'].unique()
cycle_areas5 = []
for cycle_index5 in unique_cycles5:
    # 提取该循环的温度数据
    cycle_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Voltage']
    time_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Test_Time']

    timt_point5 = np.diff(time_data5)
    area5 = trapz(cycle_data5, dx=timt_point5)  # 假设数据点之间的间隔为 1
    cycle_areas5.append(area5)

unique_cycles28 = mindis28['Cycle_Index'].unique()
cycle_areas28 = []
for cycle_index28 in unique_cycles28:
    # 提取该循环的温度数据
    cycle_data28 = mindis28.loc[mindis28['Cycle_Index'] == cycle_index28, 'Voltage']
    time_data28 = mindis28.loc[mindis28['Cycle_Index'] == cycle_index28, 'Test_Time']

    timt_point28 = np.diff(time_data28)
    area28 = trapz(cycle_data28, dx=timt_point28)  # 假设数据点之间的间隔为 1
    cycle_areas28.append(area28)

unique_cycles29 = mindis29['Cycle_Index'].unique()
cycle_areas29 = []
for cycle_index29 in unique_cycles29:
    # 提取该循环的温度数据
    cycle_data29 = mindis29.loc[mindis29['Cycle_Index'] == cycle_index29, 'Voltage']
    time_data29 = mindis29.loc[mindis29['Cycle_Index'] == cycle_index29, 'Test_Time']

    timt_point29 = np.diff(time_data29)
    area29 = trapz(cycle_data29, dx=timt_point29)  # 假设数据点之间的间隔为 1
    cycle_areas29.append(area29)

cycle_areas = pd.Series(cycle_areas)
cycle_areas5 = pd.Series(cycle_areas5)
cycle_areas28 = pd.Series(cycle_areas28)
cycle_areas29 = pd.Series(cycle_areas29)
'''
pearson_corr28 = cycle_areas28.corr(soh28)
print("每个循环的温度曲线覆盖的面积：", pearson_corr28)

plt.plot(cycle_areas28, label='ch4', color='r')
plt.plot(cycle_areas29, label='ch5', color='g')
plt.show()
'''

# 等时间间隔温度的上升（700s）
first_rows = discharge.groupby('Cycle_Index').first()
first_rows5 = discharge5.groupby('Cycle_Index').first()
first_rows28 = discharge28.groupby('Cycle_Index').first()
first_rows29 = discharge29.groupby('Cycle_Index').first()


def find_row_after_700sec(group):
    first_row = group.iloc[0]  # 获取第一行
    time_after_700sec = first_row['Test_Time'] + 700  # 计算过了 700 秒后的时间点
    row_after_700sec = group[group['Test_Time'] >= time_after_700sec].head(1)  # 找到时间超过 700 秒的第一行
    return row_after_700sec


# 找到每个 cycle 第一行基础上过了 700 秒的那一行
rows_after_700sec = discharge.groupby('Cycle_Index').apply(find_row_after_700sec)
rows_after_700sec5 = discharge5.groupby('Cycle_Index').apply(find_row_after_700sec)
rows_after_700sec28 = discharge28.groupby('Cycle_Index').apply(find_row_after_700sec)
rows_after_700sec29 = discharge29.groupby('Cycle_Index').apply(find_row_after_700sec)

f_t = first_rows.iloc[:, 3]
f_t5 = first_rows5.iloc[:, 3]
f_t28 = first_rows28.iloc[:, 3]
f_t29 = first_rows29.iloc[:, 3]

l_t = rows_after_700sec.iloc[:, 4]
l_t5 = rows_after_700sec5.iloc[:, 4]
l_t28 = rows_after_700sec28.iloc[:, 4]
l_t29 = rows_after_700sec29.iloc[:, 4]

f_t.index = range(len(f_t))
f_t5.index = range(len(f_t5))
f_t28.index = range(len(f_t28))
f_t29.index = range(len(f_t29))

l_t.index = range(len(l_t))
l_t5.index = range(len(l_t5))
l_t28.index = range(len(l_t28))
l_t29.index = range(len(l_t29))

dt = l_t - f_t
dt5 = l_t5 - f_t5
dt28 = l_t28 - f_t28
dt29 = l_t29 - f_t29

# 提取一个容量特征
max_cap_idx28 = df28.groupby('Cycle_Index')['Charge_Capacity'].idxmax()
c28 = df28.loc[max_cap_idx28].reset_index(drop=True)
max_capacity28 = c28.iloc[:, 8]

max_cap_idx29 = df29.groupby('Cycle_Index')['Charge_Capacity'].idxmax()
c29 = df29.loc[max_cap_idx29].reset_index(drop=True)
max_capacity29 = c29.iloc[:, 8]

'''
plt.plot(max_capacity28, label='ch28', color='g')
plt.plot(max_capacity29, label='ch29', color='r')
plt.show()
'''

'''
# 等容量充电时间
charge28 = df28[(df28['Charge_Capacity'] > 0.79999) ]
charge29 = df29[(df29['Charge_Capacity'] > 0.67999) ]

last_charge_v28 = charge28.groupby('Cycle_Index').first().reset_index()
last_charge_vt28 = last_charge_v28.iloc[:, 2]

first_charge_v28=df28.groupby('Cycle_Index').first().reset_index()
first_charge_vt28 = first_charge_v28.iloc[:, 2]

last_charge_v29 = charge29.groupby('Cycle_Index').first().reset_index()
last_charge_vt29 = last_charge_v29.iloc[:, 2]

first_charge_v29=df29.groupby('Cycle_Index').first().reset_index()
first_charge_vt29 = first_charge_v29.iloc[:, 2]

capt28=last_charge_vt28-first_charge_vt28
capt29=last_charge_vt29-first_charge_vt29

pearson728 = capt28.corr(soh28)
print("等时间间隔温度变化：", pearson728)
pearson729 = capt29.corr(soh29)
print("等时间间隔温度变化：", pearson729)

plt.plot(capt28, label='ch28', color='g')
plt.plot(capt29, label='ch29', color='r')
plt.show()
'''

'''
pearson128 = dt28.corr(soh28)
print("等时间间隔温度变化：", pearson128)
pearson129 = dt29.corr(soh29)
print("等时间间隔温度变化：", pearson129)

pearson428 = mint28.corr(soh28)
print("最低温度对应时间：", pearson428)
pearson429 = mint29.corr(soh29)
print("最低温度对应时间：", pearson429)

pearson328 = dyj28.corr(soh28)
print("等时间间隔压降变化：", pearson328)
pearson329 = dyj29.corr(soh29)
print("等时间间隔压降变化：", pearson329)



pearson528 = maxt28.corr(soh28)
print("最大温度对应时间：", pearson528)
pearson529 = maxt29.corr(soh29)
print("最大温度对应时间：", pearson529)

pearson228 = cycle_areas28.corr(soh28)
print("放电过程电压覆盖面积：", pearson228)
pearson229 = cycle_areas29.corr(soh29)
print("放电过程电压覆盖面积：", pearson229)

plt.plot(dt28, label='ch28', color='g')
plt.plot(dt29, label='ch29', color='r')
plt.show()

plt.plot(mint28, label='ch28', color='g')
plt.plot(mint29, label='ch29', color='r')
plt.show()

plt.plot(dyj28, label='ch28', color='g')
plt.plot(dyj29, label='ch29', color='r')
plt.show()


plt.plot(maxt28, label='ch28', color='g')
plt.plot(maxt29, label='ch29', color='r')
plt.show()

plt.plot(cycle_areas28, label='ch28', color='g')
plt.plot(cycle_areas29, label='ch29', color='r')
plt.show()

'''

# 等压升时间
charge28 = df28[(df28['Charge_Capacity']<= 1.0501)]
charge29 = df29[(df29['Charge_Capacity']<= 1.0501)]
vc28 = charge28[(charge28['Voltage'] > 2.79999) & (charge28['Voltage'] < 3.519999) & (charge28['Charge_Capacity'] < 0.8)]
vc29 = charge29[(charge29['Voltage'] > 2.79999) & (charge29['Voltage'] < 3.519999)& (charge29['Charge_Capacity'] < 0.8)]


first_vc28=vc28.groupby('Cycle_Index').first().reset_index()
first_vct28=first_vc28.iloc[:, 2]
first_vc29=vc29.groupby('Cycle_Index').first().reset_index()
first_vct29=first_vc29.iloc[:, 2]

last_vc28=vc28.groupby('Cycle_Index').last().reset_index()
last_vct28=last_vc28.iloc[:, 2]
last_vc29=vc29.groupby('Cycle_Index').last().reset_index()
last_vct29=last_vc29.iloc[:, 2]

dys28=last_vct28-first_vct28
dys29=last_vct29-first_vct29



'''
pearson_corr28 = dys28.corr(soh28)
print("等时间间隔温度变化：", pearson_corr28)
pearson_corr29 = dys29.corr(soh29)
print("等时间间隔温度变化：", pearson_corr29)

plt.plot(dys28, label='ch4', color='g')
plt.plot(dys29, label='ch5', color='r')
plt.show()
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

features1 = mint29.values.reshape(-1, 1)
features2 = dyj29.values.reshape(-1, 1)
features3 = maxt29.values.reshape(-1, 1)
features4 = dys29.values.reshape(-1, 1)
features5 = cycle_areas29.values.reshape(-1, 1)
features6 = max_capacity29.values.reshape(-1, 1)

features1 = scaler.fit_transform(features1)
features2 = scaler.fit_transform(features2)
features3 = scaler.fit_transform(features3)
features4 = scaler.fit_transform(features4)
features5 = scaler.fit_transform(features5)
features6 = scaler.fit_transform(features6)

features1=torch.FloatTensor(features1)
features2=torch.FloatTensor(features2)
features3=torch.FloatTensor(features3)
features4=torch.FloatTensor(features4)
features5=torch.FloatTensor(features5)
features6=torch.FloatTensor(features6)

labels28 =soh28.values
labels29=soh29.values

labels = torch.FloatTensor(labels29)
labels5 = torch.FloatTensor(labels28)

test_features1 = mint28.values.reshape(-1, 1)
test_features2 = dyj28.values.reshape(-1, 1)
test_features3 = maxt28.values.reshape(-1, 1)
test_features4 = dys28.values.reshape(-1, 1)
test_features5 = cycle_areas28.values.reshape(-1, 1)
test_features6 = max_capacity28.values.reshape(-1, 1)

test_features1 =scaler.fit_transform(test_features1)
test_features2 =scaler.fit_transform(test_features2)
test_features3 =scaler.fit_transform(test_features3)
test_features4 =scaler.fit_transform(test_features4)
test_features5 =scaler.fit_transform(test_features5)
test_features6 =scaler.fit_transform(test_features6)

test_features1 = torch.FloatTensor(test_features1)
test_features2 = torch.FloatTensor(test_features2)
test_features3 = torch.FloatTensor(test_features3)
test_features4 = torch.FloatTensor(test_features4)
test_features5 = torch.FloatTensor(test_features5)
test_features6 = torch.FloatTensor(test_features6)

def build_knn_graph(features1, features2, k):
    # 计算特征之间的欧氏距离
    dist_matrix = np.sqrt(((features1[:, None, :] - features1) ** 2).sum(-1) + ((features2[:, None, :] - features2) ** 2).sum(-1))
    # 找到每个节点的 k 个最近邻
    _, indices = torch.topk(torch.tensor(dist_matrix, dtype=torch.float32).clone().detach(), k=k + 1, largest=False)

    # 构建图
    src = np.repeat(np.arange(len(features1)), k)
    dst = indices[:, 1:].flatten()
    return dgl.graph((src, dst), num_nodes=len(features1))
'''
class Graphsage(nn.Module):
    def __init__(self, in_feats, hidden_size, dropout):
        super(Graphsage, self).__init__()
        self.conv1 = dglnn.SAGEConv(in_feats , hidden_size, 'mean')
        self.conv2 = dglnn.SAGEConv(hidden_size, hidden_size, 'mean')
        self.conv3 = dglnn.SAGEConv(hidden_size, 1, 'mean')
        self.dropout = nn.Dropout(dropout)

    def forward(self, g, features1, features2):
        combined_features = torch.cat((features1, features2), dim=1)
        x = self.conv1(g, combined_features)
        x = F.leaky_relu(x)
        x = self.dropout(x)
        x = self.conv2(g, x)
        x = F.leaky_relu(x)
        x = self.dropout(x)
        x = self.conv3(g, x)
        return x

'''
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

model = Graphsage(in_feats=2, hidden_size=108)

#criterion = nn.L1Loss()
criterion = nn.MSELoss()

optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.098)

def train_model_regression(model, graph, features2, features4, labels, criterion, optimizer, num_epochs=400):
    for epoch in range(num_epochs):
        model.train()
        predictions = model(graph, features2, features4).squeeze()  # 移除维度为1的维度
        loss = criterion(predictions, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 1 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')


# 在 train_model_regression 函数中调用模型的 forward 方法时，传递 features2 参数
predictions=train_model_regression(model, graph, features2, features4, labels, criterion, optimizer)


with torch.no_grad():
    model.eval()
    predictions5 = model(test_graph, test_features2, test_features4).squeeze()  # 移除维度为1的维度

from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(labels5, predictions5))
print('Test RMSE: %.6f' % rmse)
mae = mean_absolute_error(labels5, predictions5)
print('Test MAE: %.6f' % mae)

import pandas as pd

import pandas as pd

import pandas as pd


def save_predictions_to_csv(predictions, rmse, mae, filename):
    try:
        df = pd.read_csv(filename)
        if 'Prediction' in df.columns:
            num_existing_columns = len(df.columns)
            new_column_index = num_existing_columns // 2 * 2 + 1  # 每隔两列添加一列
            column_name = f'Prediction_{new_column_index}'  # 新列的名称
            if len(predictions) < len(df):
                predictions = predictions + [None]  # 补充一个 None 到末尾
            df.insert(new_column_index, column_name, predictions)
            df.to_csv(filename, index=False)
    except FileNotFoundError:
        df = pd.DataFrame({'Prediction': predictions})
        df.to_csv(filename, index=False)

    with open(filename, 'a') as f:
        f.write('\n')  # 添加一个空行
        f.write(f'Test RMSE: {rmse:.6f}\n')
        f.write(f'Test MAE: {mae:.6f}\n')


# 保存测试预测结果
save_predictions_to_csv(predictions5.detach().cpu().numpy(), rmse, mae, 'D:/desktop/test_predictions_and_metrics1.csv')
import pandas as pd


def save_predictions_to_csv(predictions, rmse, mae, filename):
    df = pd.DataFrame({'Prediction': predictions})
    # 保存到CSV
    df.to_csv(filename, index=False)
    with open(filename, 'a') as f:
        f.write('\n')  # 添加一个空行
        f.write(f'Test RMSE: {rmse:.6f}\n')
        f.write(f'Test MAE: {mae:.6f}\n')
# 保存测试预测结果
save_predictions_to_csv(predictions5.detach().cpu().numpy(),  rmse, mae, 'D:/desktop/test_predictions_and_metrics1.csv')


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

'''
from bayes_opt import BayesianOptimization
pbounds = {'lr': (0.001, 0.1), 'weight_decay': (0.001, 0.1), 'k': (2, 15), 'hidden_size': (16, 128),'dropout':(0.1,0.9)}
def target_function(lr, weight_decay, k, hidden_size, dropout):
    # 更新模型的超参数
    model = Graphsage(in_feats=2, hidden_size=int(hidden_size), dropout=dropout)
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
'''