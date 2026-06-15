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
selected_columns = [0, 2, 3,4, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]


cycle177 = cvt5[cvt5['cycle'] ==40]
cycle177 = cycle177.reset_index(drop=True)
current177 = cycle177.iloc[:, 3]
voltage177 = cycle177.iloc[:, 2]
temp177 = cycle177.iloc[:, 4]

cycle377 = cvt5[cvt5['cycle'] == 60]
cycle377 = cycle377.reset_index(drop=True)
current377 = cycle377.iloc[:,3]
voltage377 = cycle377.iloc[:, 2]
temp377 = cycle377.iloc[:, 4]

cycle577 = cvt5[cvt5['cycle'] == 80]
cycle577 = cycle577.reset_index(drop=True)
current577 = cycle577.iloc[:, 3]
voltage577 = cycle577.iloc[:, 2]
temp577 = cycle577.iloc[:, 4]


cycle777 = cvt5[cvt5['cycle'] == 100]
cycle777 = cycle777.reset_index(drop=True)
current777 = cycle777.iloc[:, 3]
voltage777 = cycle777.iloc[:, 2]
temp777 = cycle777.iloc[:, 4]

current177 = current177.reset_index(drop=True)
current377 = current377.reset_index(drop=True)
current577 = current577.reset_index(drop=True)
current777 = current777.reset_index(drop=True)

voltage177 = voltage177.reset_index(drop=True)
voltage377 = voltage377.reset_index(drop=True)
voltage577 = voltage577.reset_index(drop=True)
voltage777 = voltage777.reset_index(drop=True)

temp177 = temp177.reset_index(drop=True)
temp377 = temp377.reset_index(drop=True)
temp577 = temp577.reset_index(drop=True)
temp777 = temp777.reset_index(drop=True)


plt.rcParams['font.family'] = 'Times New Roman'
plt.figure(figsize=(8, 6))

x =cycle777.iloc[:, 2]
y =cycle777.iloc[:, 5]
plt.plot(y, x,color= '#A55BA4',linewidth=2.5)
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Time', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
#plt.savefig('D:/desktop/health_metrics2.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))

plt.rcParams['font.family'] = 'Times New Roman'
plt.plot(temp177, '#6DBD44',label='cycle 40', linewidth=2)
plt.plot(temp377,'#64C9D4', label='cycle 60', linewidth=2)
plt.plot(temp577, '#EE2928',label='cycle 80', linewidth=2)
plt.plot(temp777, '#A55BA4',label='cycle 100', linewidth=2)
plt.ylabel('Temp', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_temp_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(current177, '#6DBD44',label='cycle 40', linewidth=2)
plt.plot(current377,'#64C9D4', label='cycle 60', linewidth=2)
plt.plot(current577, '#EE2928',label='cycle 80', linewidth=2)
plt.plot(current777, '#A55BA4',label='cycle 100', linewidth=2)
plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper center',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_current_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(voltage177, '#6DBD44',label='cycle 40', linewidth=2)
plt.plot(voltage377,'#64C9D4', label='cycle 60', linewidth=2)
plt.plot(voltage577, '#EE2928',label='cycle 80', linewidth=2)
plt.plot(voltage777, '#A55BA4',label='cycle 100', linewidth=2)
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_voltage_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

