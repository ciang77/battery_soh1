import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K

from keras.layers import Input, Dense, LSTM ,Conv1D,Dropout,Bidirectional,Multiply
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

# 恒压充电时间
selected_columns = [0,2,3,7]
hvt=B0007.iloc[:, selected_columns]
df = pd.DataFrame(hvt)
result_df = df[df['cycle'] != 33].groupby('cycle').apply(lambda x: x[x['voltage_measured'] > 4.200001].head(1)).reset_index(drop=True)
jiec=result_df.iloc[:, 3]
end = df.groupby('cycle').last().reset_index()
jiev=end.iloc[:, 3]
new=jiev-jiec
new=new.iloc[:-1]

hvt5=B0005.iloc[:, selected_columns]
df5 = pd.DataFrame(hvt5)
result_df5 = df5[df5['cycle'] != 33].groupby('cycle').apply(lambda x: x[x['voltage_measured'] > 4.200001].head(1)).reset_index(drop=True)
jiec5=result_df5.iloc[:, 3]
end5 = df5.groupby('cycle').last().reset_index()
jiev5=end5.iloc[:, 3]
new5=jiev5-jiec5
new5=new5.iloc[:-1]
new5=new5.iloc[:-1]


soh7=pd.read_csv('D:/desktop/result/nasa/nasa7_soh.csv')
soh7=soh7['capacity']
soh5=pd.read_csv('D:/desktop/result/nasa/nasa5_soh.csv')
soh5=soh5['capacity']

from scipy.stats import spearmanr

pearson429 = new5.corr(soh5)

spearman_corr5, p_value5 = spearmanr(new5, soh5)

print("Spearman相关系数dyj:", spearman_corr5)



plt.plot(new, label='B0007', color='g')
plt.plot(new5, label='B0005', color='r')
plt.ylabel(' Constant Current Charging Time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( " Constant Current Charging Time trend", fontsize = 15)
plt.legend(loc='upper right')
plt.show()

# 文件格式为series
'''
path = 'D:/desktop/feature/'
np.savetxt(path + 'cv_charge.csv', new, delimiter=',')  # 保存训练数据
np.savetxt(path + 'cv_charge5.csv', new5, delimiter=',')  # 保存训练数据
'''