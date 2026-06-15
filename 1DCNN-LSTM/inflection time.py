import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K

from keras.layers import Input, Dense, LSTM, merge ,Conv1D,Dropout,Bidirectional,Multiply
from keras.models import Model
from keras.layers import merge
from keras.layers import Multiply
from keras.layers.core import *
from keras.layers.recurrent import LSTM
from keras.models import *
from sklearn.preprocessing import MinMaxScaler

SINGLE_ATTENTION_VECTOR = False
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()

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
    mat = loadmat('D:/pycharm/PyCharm Community Edition 2023.2.1/python learning/CNN-LSTM/' + battery + '.mat')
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

    return [ dataset_df, capacity_data_df]

B0005,cap1= load_data('B0005')
B0006,cap= load_data('B0006')
B0007,cap= load_data('B0007')
B0018,cap= load_data('B0018')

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
# 画特征走势图
plt.plot(zhuan, label='B0007', color='k')
plt.plot(zhuan5,  label='B0005', color='g')
plt.ylabel(' voltage inflection time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "voltage inflection time trend", fontsize = 15)
plt.legend(loc='upper right')
plt.show()

sl= [1,3]
sl5= [1,3]
p=result_df.iloc[:,sl]
p5=result_df5.iloc[:,sl5]

correlation_matrix = p.corr(method='pearson')
print("电池7Pearson 相关系数矩阵:")
print(correlation_matrix)

correlation_matrix = p5.corr(method='pearson')
print("电池5Pearson 相关系数矩阵:")
print(correlation_matrix)


target_labels = result_df5.iloc[:, 1]
first_element = target_labels.iloc[0]
pre_soh = (target_labels / first_element)

target_labels1 =result_df5.iloc[:, 1]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)

train_X=zhuan.values
test_X=zhuan5.values
test_X= normalize_min_max(test_X)
train_X= normalize_min_max(train_X)
train_Y=pre_soh
train_Y_array = train_Y.values
train_Y_array = train_Y_array.reshape((train_Y_array.shape[0], 1))
test_Y=pre_soh1
test_Y_array = test_Y.values
test_Y_array = test_Y_array.reshape((test_Y_array.shape[0], 1))
train_X_2d = train_X.reshape(-1, 1)
# 将 train_X 调整为三维数组，假设时间步长为1
train_X_3d = train_X_2d.reshape((train_X_2d.shape[0], 1, 1))
test_X_2d = test_X.reshape(-1, 1)
test_X_3d = test_X_2d.reshape((test_X_2d.shape[0], 1, 1))
print("Shape of train_X_3d:", train_X_3d.shape)
print("Shape of test_X_3d:", test_X_3d.shape)


input_shape = (1,1)
model = Sequential()
model.add(Conv1D(64, kernel_size=1, strides=3, activation='relu', input_shape=input_shape))
model.add(LSTM(64))
model.add(Dense(1))
model.compile(loss='mae', optimizer='adam')
history = model.fit(train_X_3d, train_Y_array, epochs=200, batch_size=20, validation_data=(test_X_3d, test_Y_array), verbose=1, shuffle = False)


plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epochs')
plt.legend(loc='upper right')
plt.show()
# 随着训练周期的增多，损失值的变化

yhat = model.predict(test_X_3d)
plt.plot(test_Y_array, label='Actual SoH', color='r')
plt.plot(yhat,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.axhline(y=0.8, linestyle='--', color='k', label='age ending')
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()



from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(test_Y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_Y, yhat)
print('Test MAE: %.3f' % mae)


