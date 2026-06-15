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
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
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
soh5=pd.read_csv('D:/desktop/soh5.csv')
soh5=soh5['capacity']

# 恒压充电时间
selected_columns = [0,2,3,7]
hvt5=B0005.iloc[:, selected_columns]
df5 = pd.DataFrame(hvt5)

result_df5 = df5[df5['cycle'] != 33].groupby('cycle').apply(lambda x: x[x['voltage_measured'] > 4.200001].head(1)).reset_index(drop=True)
jiec5=result_df5.iloc[:, 3]
end5 = df5.groupby('cycle').last().reset_index()
jiev5=end5.iloc[:, 3]
new5=jiev5-jiec5
new5=new5.iloc[:-1]
cvtime5=new5.iloc[:-1]

corr1 = new5.corr(soh5, method='pearson')
print(corr1,"cvtime")


# 恒流充电时间
result_df = df5[df5['cycle'] != 33].groupby('cycle').apply(lambda x: x[x['voltage_measured'] > 4.200001].iloc[1] if len(x[x['voltage_measured'] > 4.200001]) > 1 else None).reset_index(drop=True)
cctime5=result_df.iloc[:, 3]
cctime5=jiec5.iloc[:-1]
corr2 = cctime5.corr(soh5, method='pearson')
print(corr2,"cctime5")

df_filtered = df5[df5['cycle'] != 33]
cc_area = (
    df_filtered
    .groupby('cycle')
    .apply(
        lambda x: np.trapz(
            x[x['voltage_measured'] < 4.2]['current_measured'],
            x[x['voltage_measured'] < 4.2]['Time']
        )
    )
)

cc_area = cc_area.iloc[:-1]



cv_area = (
    df_filtered
    .groupby('cycle')
    .apply(
        lambda x: np.trapz(
            x[x['voltage_measured'] >= 4.2]['current_measured'],
            x[x['voltage_measured'] >= 4.2]['Time']
        )
    )
)

cv_area = cv_area.iloc[:-1]


corr3 = cc_area.corr(soh5, method='pearson')
print(corr3,"ccarea5")

corr4 = cv_area.corr(soh5, method='pearson')
print(corr4,"cvarea5")



from minepy import MINE

# 初始化 MINE 对象
mine = MINE(alpha=0.4, c=15)


features = {
    "cctime5": cctime5,
    "cvtime5": cvtime5,
    "cc_area": cc_area,
    "cv_area": cv_area
}

# 循环计算 MIC
for name, feat in features.items():
    mine.compute_score(feat.values, soh5.values)
    print(f"{name} vs SOH: MIC = {mine.mic():.4f}")
