import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd


SINGLE_ATTENTION_VECTOR = False
def create_dataset(dataset, look_back):
    '''
    Processing the data
    '''
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]

        dataX.append(a)
        dataY.append(dataset[i + look_back, :])
    TrainX = np.array(dataX)
    Train_Y = np.array(dataY)

    return TrainX, Train_Y

def NormalizeMult(data):
    # normalize used for denormalization
    data = np.array(data)
    normalize = np.arange(2 * data.shape[1], dtype='float64')

    normalize = normalize.reshape(data.shape[1], 2)
    print(normalize.shape)
    for i in range(0, data.shape[1]):
        # Column i
        list = data[:, i]
        listlow, listhigh = np.percentile(list, [0, 100])
        # print(i)
        normalize[i, 0] = listlow
        normalize[i, 1] = listhigh
        delta = listhigh - listlow
        if delta != 0:
            # Row j
            for j in range(0, data.shape[0]):
                data[j, i] = (data[j, i] - listlow) / delta
    return data, normalize

def load_data(battery):
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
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
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature, capacity,
                                voltage_measured, current_measured,
                                temperature_measured, current_load,
                                voltage_load, Time])

            capacity_data.append([counter + 1, ambient_temperature, capacity])
            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'capacity', 'voltage_measured',
                                       'current_measured', 'temperature_measured',
                                       'current_load', 'voltage_load', 'Time'])

    capacity_data_df = pd.DataFrame(data=capacity_data,
                                    columns=['cycle', 'ambient_temperature',
                                             'capacity'])
    grouped_data = dataset_df.groupby(['cycle'])
    average_data = grouped_data[['voltage_measured', 'capacity', 'current_measured', 'temperature_measured',
                                 'current_load', 'voltage_load', 'Time']].mean().reset_index()

    # 随机保留一行并删除其余重复行
    # dataset_df = dataset_df.sample(frac=1)  # Shuffle the rows
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'])
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    return [dataset_df, capacity_data_df]
from sklearn.preprocessing import MinMaxScaler
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()
B0005, cap5 = load_data('B0005')
B0006, cap6 = load_data('B0006')
B0007, cap7 = load_data('B0007')
selected_columns = [0, 2, 3, 5,8]


cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

selected_columns1 = [0, 3, 4,8]


v7= cvt7[(cvt7['voltage_measured'] > 3.8) & (cvt7['voltage_measured'] <4.05)]
v5= cvt5[(cvt5['voltage_measured'] > 3.6999)  & (cvt5['temperature_measured'] < 40)]
v6= cvt6[(cvt6['voltage_measured'] > 3.6999)  & (cvt6['temperature_measured'] < 40)]


last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]
last_v6 = v6.groupby('cycle').last().reset_index()
last_vt6 = last_v6.iloc[:, 4]

dyj7 = last_vt7
dyj5 = last_vt5
dyj6 = last_vt6

capacity7=last_v7.iloc[:, 1]
capacity5=last_v5.iloc[:, 1]
capacity6=last_v6.iloc[:, 1]

first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)

max_temp_idx7 = cvt7.groupby('cycle')['temperature_measured'].idxmax()
f7=cvt7.loc[max_temp_idx7].reset_index(drop=True)
max_Temperature7=f7.iloc[:, 3]
maxt7=f7.iloc[:, 4]

max_temp_idx5 = cvt5.groupby('cycle')['temperature_measured'].idxmax()
f5=cvt5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 3]
maxt5=f5.iloc[:, 4]

max_temp_idx6 = cvt6.groupby('cycle')['temperature_measured'].idxmax()
f6=cvt6.loc[max_temp_idx6].reset_index(drop=True)
max_Temperature6=f6.iloc[:, 3]
maxt6=f6.iloc[:, 4]


# 提取放电过程中电压截止的时间
selected_columns = [0,2,3,8]
dvt=B0007.iloc[:, selected_columns]
df = pd.DataFrame(dvt)
result_df = df.groupby('cycle').last().reset_index()
jie=result_df.iloc[:, 3]

selected_columns5 = [0,2,3,8]
dvt5=B0005.iloc[:, selected_columns5]
df5 = pd.DataFrame(dvt5)
result_df5 = df5.groupby('cycle').last().reset_index()
jie5=result_df5.iloc[:, 3]

# 提取放电过程中电压转折的时间
selected_columns = [0,2,3,8]
zvt=B0007.iloc[:, selected_columns]
df = pd.DataFrame(zvt)
result_df = df.groupby('cycle').apply(lambda group: group[group['voltage_measured'].diff() < 0].iloc[-1]).reset_index(drop=True)
zhuan=result_df.iloc[:, 3]

selected_columns5 = [0,2,3,8]
zvt5=B0005.iloc[:, selected_columns5]
df5 = pd.DataFrame(zvt5)
result_df5 = df5.groupby('cycle').apply(lambda group: group[group['voltage_measured'].diff() < 0].iloc[-1]).reset_index(drop=True)
zhuan5=result_df5.iloc[:, 3]




pearson_dyj = dyj5.corr(soh5)
print("pearson_dyj", pearson_dyj)

pearson_maxt = maxt5.corr(soh5)
print("pearson_maxt", pearson_maxt)

pearson_jie = jie5.corr(soh5)
print("pearson_jie", pearson_jie)

pearson_zhuan= zhuan5.corr(soh5)
print("pearson_zhuan", pearson_zhuan)

pearson_maxTemp = max_Temperature5.corr(soh5)
print("pearson_maxTemp", pearson_maxTemp)


plt.rc('font', family='Times New Roman')
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import entropy
import seaborn as sns
import matplotlib.pyplot as plt

features = np.vstack([jie5, maxt5, max_Temperature5,dyj5, zhuan5 ]).T
feature_names = ['H1', 'H2', 'H3', 'H4', 'H5']

N_features = features.shape[1]
MI_matrix = np.zeros((N_features, N_features))

for i in range(N_features):
    for j in range(N_features):
        if i != j:
            MI_matrix[i,j] = mutual_info_regression(features[:, i].reshape(-1,1), features[:, j])[0]
        else:
            hist, _ = np.histogram(features[:, i], bins=10, density=True)
            hist = hist + 1e-12
            MI_matrix[i,i] = entropy(hist, base=2)

MI_df = pd.DataFrame(MI_matrix, columns=feature_names, index=feature_names)
print(MI_df)

import matplotlib.pyplot as plt
import seaborn as sns

# plt.figure(figsize=(8,6))
#
# # 绘制热力图
# ax = sns.heatmap(
#     MI_df,
#     annot=True,             # 显示数值
#     fmt=".4f",              # 数值格式
#     cmap='viridis',         # 颜色渐变
#     cbar_kws={'label': 'Mutual Information',},  # 颜色条标签
#     linewidths=0.5,
#     linecolor='gray'
# )
#
#
#
# # 设置坐标轴刻度字体大小
# ax.tick_params(axis='x', labelsize=20)
# ax.tick_params(axis='y', labelsize=20)
#
# # 调整颜色条刻度字体大小
# colorbar = ax.collections[0].colorbar
# colorbar.set_label('Mutual Information', fontsize=20)  # 标签字体大小
# colorbar.ax.tick_params(labelsize=20)
# plt.tight_layout()
# plt.savefig('D:/desktop/MI.svg', dpi=300, bbox_inches='tight')
# plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8,6))
ax = sns.heatmap(
    MI_df,
    annot=True,
    fmt=".4f",
    cmap='Blues',  # ✅ 蓝白配色，学术感最强
    annot_kws={"size":14, "weight":'bold', "color":'black'},
    cbar_kws={'label': 'Mutual Information'},
    linewidths=0.5,
    linecolor='white'
)

ax.tick_params(axis='x', labelsize=16, rotation=45)
ax.tick_params(axis='y', labelsize=16)
colorbar = ax.collections[0].colorbar
colorbar.set_label('Mutual Information', fontsize=16)
colorbar.ax.tick_params(labelsize=14)

plt.tight_layout()
plt.savefig('D:/desktop/MI_blue.png', dpi=300, bbox_inches='tight')
plt.show()


