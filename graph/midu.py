import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *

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
B0006, cap6 = load_data('B0018')
B0007, cap7 = load_data('B0007')


selected_columns = [0, 2, 3, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

v7= cvt7[(cvt7['voltage_measured'] > 3.6999) & (cvt7['temperature_measured'] < 40)]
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

selected_columns6 = [0,2,3,8]
zvt6=B0006.iloc[:, selected_columns6]
df6 = pd.DataFrame(zvt6)
result_df6 = df6.groupby('cycle').apply(lambda group: group[group['voltage_measured'].diff() < 0].iloc[-1]).reset_index(drop=True)
zhuan6=result_df6.iloc[:, 3]
'''
plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( dyj5, '#6DBD44',  label='B0005')
plt.plot( dyj7, '#64C9D4',  label='B0007')
plt.plot( dyj6, '#EE2928',  label='B0018')


plt.ylabel('Constant voltage time', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/NASA_feature.svg', dpi=300, bbox_inches='tight')
plt.show()



plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( maxt5, '#6DBD44',  label='B0005')
plt.plot( maxt7, '#64C9D4',  label='B0007')
plt.plot( maxt6, '#EE2928',  label='B0018')


plt.ylabel('Max temperature time', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/NASA_feature1.svg', dpi=300, bbox_inches='tight')
plt.show()



plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( zhuan5, '#6DBD44',  label='B0005')
plt.plot( zhuan, '#64C9D4',  label='B0007')
plt.plot( zhuan6, '#EE2928',  label='B0018')

plt.ylabel('Inflection voltage time', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/NASA_feature2.svg', dpi=300, bbox_inches='tight')
plt.show()
'''
import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.rcParams['font.family'] = 'Times New Roman'
custom_colors = ['#6DBD44','#64C9D4', '#EE2928', '#A55BA4']

sns.kdeplot(dyj5, label='B0005', fill=True, color=custom_colors[0])
sns.kdeplot(dyj6, label='B0006', fill=True, color=custom_colors[1])
sns.kdeplot(dyj7, label='B0007', fill=True, color=custom_colors[2])

plt.xlabel('Feature Value',fontsize = 20)
plt.ylabel('Density',fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/midu_nasa_dyj.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.rcParams['font.family'] = 'Times New Roman'
custom_colors = ['#6DBD44','#64C9D4', '#EE2928', '#A55BA4']

sns.kdeplot(maxt5, label='B0005', fill=True, color=custom_colors[0])
sns.kdeplot(maxt7, label='B0007', fill=True, color=custom_colors[2])
sns.kdeplot(maxt6, label='B0018', fill=True, color=custom_colors[1])

plt.xlabel('Feature Value',fontsize = 20)
plt.ylabel('Density',fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/midu_nasa_maxt.svg', dpi=300, bbox_inches='tight')
plt.show()

