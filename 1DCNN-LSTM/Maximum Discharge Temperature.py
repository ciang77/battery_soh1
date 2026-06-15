import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, merge ,Conv1D,Dropout,Bidirectional,Multiply
from keras.models import Model
from keras.layers import merge
from keras.layers import Multiply
from keras.layers.core import *
from keras.layers.recurrent import LSTM
from keras.models import *

SINGLE_ATTENTION_VECTOR = False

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
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()

B0005,cap1= load_data('B0005')
B0007,cap= load_data('B0007')


selected_columns = [0,2,5,8]
mvt=B0007.iloc[:, selected_columns]
df = pd.DataFrame(mvt)
max_temp_idx = df.groupby('cycle')['temperature_measured'].idxmax()
# 使用索引提取相应的行，并重新设置索引
result_df = df.loc[max_temp_idx].reset_index(drop=True)

max_temp=result_df.iloc[:, 2]

selected_columns5 = [0,2,5,8]
mvt5=B0005.iloc[:, selected_columns5]
df5 = pd.DataFrame(mvt5)
max_temp_idx5 = df5.groupby('cycle')['temperature_measured'].idxmax()
# 使用索引提取相应的行，并重新设置索引
result_df5 = df5.loc[max_temp_idx5].reset_index(drop=True)

max_temp5=result_df5.iloc[:, 2]



plt.plot(max_temp, label='B0007', color='r')
plt.plot(max_temp5,  label='B0005', color='g')
plt.ylabel('Maximum Discharge Temperature', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( " Maximum Discharge Temperature", fontsize = 15)
plt.legend(loc='upper right')
plt.show()

sl= [1,2]
sl5= [1,2]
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

train_X=max_temp.values
test_X=max_temp5.values
test_X= normalize_min_max(test_X)
train_X= normalize_min_max(train_X)

train_Y=pre_soh
train_Y_array = train_Y.values
train_Y_array = train_Y_array.reshape((train_Y_array.shape[0], 1))

test_Y=pre_soh1
test_Y_array = test_Y.values
test_Y_array = test_Y_array.reshape((test_Y_array.shape[0], 1))

train_X_2d = train_X.reshape(-1, 1)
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

