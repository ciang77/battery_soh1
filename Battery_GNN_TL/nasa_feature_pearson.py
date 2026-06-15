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

# soh
target_labels = result_cvt.iloc[:, 1]
first_element = target_labels.iloc[0]
soh = (target_labels / first_element)

soh= soh.reset_index(drop=True)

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


# 提取放电过程中电压转折的时间
selected_columns = [0,2,3,8]
zvt=B0007.iloc[:, selected_columns]
dfz = pd.DataFrame(zvt)
result_dfz = dfz.groupby('cycle').apply(lambda group: group[group['voltage_measured'].diff() < 0].iloc[-1]).reset_index(drop=True)
zhuan=result_dfz.iloc[:, 3]





dyj = dyj.reset_index(drop=True)
max_temp = max_temp.reset_index(drop=True)
jiev = jiev.reset_index(drop=True)
maxt = maxt.reset_index(drop=True)
cct = cct.reset_index(drop=True)
zhuan = zhuan.reset_index(drop=True)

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




plt.rcParams['font.family'] = 'Times New Roman'




plt.rcParams['font.family'] = 'Times New Roman'

import matplotlib.pyplot as plt

# 假设 jiev, dyj, cct, zhuan, max_temp 是已定义的系列数据
data_list = [jiev, dyj, cct, zhuan, max_temp]
labels = ['H1', 'H2', 'H3', 'H4', 'H5']
colors = ['#6DBD44', '#A55BA4', '#EE2928', '#B5CD51', '#64C9D4']


# 创建五个子图
fig, axes = plt.subplots(5, 1, figsize=(8, 6), sharex=True, sharey=True)

for ax, data, label, color in zip(axes, data_list, labels, colors):
    ax.plot(data, color, label=label, linewidth=2)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend(loc='upper right', fontsize=10, framealpha=0, handlelength=1, handleheight=1)

# 设置 x 和 y 轴标签在图的中间
fig.text(0.5, 0.04, 'Cycle', ha='center', fontsize=16)  # x轴标签
fig.text(0.04, 0.5, 'Health Indicators', va='center', rotation='vertical', fontsize=16)  # y轴标签

# 调整布局
plt.tight_layout(rect=[0.1, 0.1, 0.95, 0.95])  # 确保整体布局不遮挡标签
plt.savefig('D:/desktop/feature_5.svg', dpi=300, bbox_inches='tight')
plt.show()










