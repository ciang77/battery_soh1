import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
plt.rc('font', family='Times New Roman')
from keras.layers import Input, Dense, LSTM ,Conv1D,Dropout,Bidirectional,Multiply
from keras.models import Model

from keras.layers import Multiply
from keras.layers.core import *

from keras.models import *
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
from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
import os
from random import seed
from sklearn.metrics import r2_score
import numpy as np

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam

from tensorflow.python.keras import Input
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from keras.models import Model
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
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

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'charge':
            ambient_temperature = row['ambient_temperature'][0][0]

            data = row['data']

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                voltage_measured = data[0][0]['Voltage_measured'][0][j]
                current_measured = data[0][0]['Current_measured'][0][j]
                temperature_measured = data[0][0]['Temperature_measured'][0][j]
                current_charge = data[0][0]['Current_charge'][0][j]
                voltage_charge = data[0][0]['Voltage_charge'][0][j]
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature,
                                voltage_measured, current_measured,
                                temperature_measured, current_charge,
                                voltage_charge, Time])

            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'voltage_measured', 'current_measured',
                                       'temperature_measured', 'current_charge',
                                       'voltage_charge', 'Time'])

    return dataset_df

B0005= load_data('B0005')
B0007= load_data('B0007')

selected_columns = [0,2,3,4,7]
hvt=B0005.iloc[:, selected_columns]
hvt = hvt[(hvt['cycle'] != 33) & (hvt['cycle'] != 170)]


indices_to_keep = hvt['voltage_measured'] <= 4.3
filtered_df = hvt[indices_to_keep]
#1 voltage,2 current,3 temp

selected_columns1 = [0,1]
voltage7=filtered_df.iloc[:,selected_columns1]

# 充电电流电压温度图，

cycle177 = hvt[hvt['cycle'] ==40]
cycle177 = cycle177.reset_index(drop=True)
current177 = cycle177.iloc[:, 2]
voltage177 = cycle177.iloc[:, 1]
temp177 = cycle177.iloc[:, 3]

cycle377 = hvt[hvt['cycle'] == 60]
cycle377 = cycle377.reset_index(drop=True)
current377 = cycle377.iloc[:,2]
voltage377 = cycle377.iloc[:, 1]
temp377 = cycle377.iloc[:, 3]

cycle577 = hvt[hvt['cycle'] == 80]
cycle577 = cycle577.reset_index(drop=True)
current577 = cycle577.iloc[:, 2]
voltage577 = cycle577.iloc[:, 1]
temp577 = cycle577.iloc[:, 3]


cycle777 = hvt[hvt['cycle'] == 100]
cycle777 = cycle777.reset_index(drop=True)
current777 = cycle777.iloc[:, 2]
voltage777 = cycle777.iloc[:, 1]
temp777 = cycle777.iloc[:, 3]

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

plt.figure(figsize=(8, 6))

plt.rcParams['font.family'] = 'Times New Roman'
plt.plot(temp177, '#6DBD44',label='cycle 40')
plt.plot(temp377,'#64C9D4', label='cycle 60')
plt.plot(temp577, '#EE2928',label='cycle 80')
plt.plot(temp777, '#A55BA4',label='cycle 100')
plt.ylabel('Temp', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_temp_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(current177, '#6DBD44',label='cycle 40')
plt.plot(current377,'#64C9D4', label='cycle 60')
plt.plot(current577, '#EE2928',label='cycle 80')
plt.plot(current777, '#A55BA4',label='cycle 100')
plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_current_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(voltage177, '#6DBD44',label='cycle 40')
plt.plot(voltage377,'#64C9D4', label='cycle 60')
plt.plot(voltage577, '#EE2928',label='cycle 80')
plt.plot(voltage777, '#A55BA4',label='cycle 100')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_voltage_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

##
grouped_data = voltage7.groupby('cycle')['voltage_measured']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]
longest_sublist = max(cycles_data, key=len)

feature1 = np.array(cycles_data)
cycle10 = feature1[9]
cycle50 = feature1[49]
cycle90 = feature1[89]
cycle130 = feature1[129]

plt.figure(figsize=(8, 6))
plt.plot(cycle10, '#6DBD44',label='cycle 10')
plt.plot(cycle50,'#64C9D4', label='cycle 50')
plt.plot(cycle90, '#EE2928',label='cycle 90')
plt.plot(cycle130, '#A55BA4',label='cycle 130')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/_voltage.svg', dpi=300, bbox_inches='tight')
plt.show()


import numpy as np
from scipy.interpolate import interp1d

longest_length = max(len(sublist) for sublist in cycles_data)
longest_length1, longest_index = max((len(sublist), i) for i, sublist in enumerate(cycles_data))

x_values = np.arange(longest_length)

interpolated_data = []
for sublist in cycles_data:
    interp_func = interp1d(np.arange(len(sublist)), sublist, kind='linear', fill_value="extrapolate")
    interpolated_sublist = interp_func(np.linspace(0, len(sublist) - 1, longest_length))
    interpolated_data.append(interpolated_sublist)


feature = np.array(interpolated_data)

cycle_10 = feature[9]
cycle_50 = feature[49]
cycle_90 = feature[89]
cycle_130 = feature[129]

plt.figure(figsize=(8, 6))
plt.plot(cycle_10, '#6DBD44',label='cycle 10')
plt.plot(cycle_50,'#64C9D4', label='cycle 50 ')
plt.plot(cycle_90, '#EE2928',label='cycle 90')
plt.plot(cycle_130, '#A55BA4',label='cycle 130')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/voltage_.svg', dpi=300, bbox_inches='tight')
plt.show()