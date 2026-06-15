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

# 等压降时间和最大温度对应的时间
# 提取等压降时间，（4.2-3.5） B0007
selected_columns = [0,2,3,8]
cvt=B0007.iloc[:, selected_columns]

df = pd.DataFrame(cvt)
c = df[(df['voltage_measured'] > 3.49) & (df['voltage_measured'] < 3.51)]
result_df = c.drop_duplicates(subset='cycle')
dyj = result_df.iloc[:, 3]


# 提取等压降时间，4.2-3.5 B0005
selected_columns = [0,2,3,8]
cvt5=B0005.iloc[:, selected_columns]
df5 = pd.DataFrame(cvt5)
c5 = df5[(df5['voltage_measured'] > 3.49) & (df5['voltage_measured'] < 3.51)]
result_df5 = c5.drop_duplicates(subset='cycle')
dyj5 = result_df5.iloc[:, 3]
dyj5 = dyj5.reset_index(drop=True)
dyj=dyj.reset_index(drop=True)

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

sel1 = [0,2,5,8]
mvt5=B0005.iloc[:, sel1]
dfm5 = pd.DataFrame(mvt5)
max_temp_idx5 = dfm5.groupby('cycle')['temperature_measured'].idxmax()
# 使用索引提取相应的行，并重新设置索引
result_df5 = dfm5.loc[max_temp_idx5].reset_index(drop=True)
# 将索引加一
result_df5.index += 1
maxt5=result_df5.iloc[:, 3]

target_labels = result_df.iloc[:, 1]
first_element = target_labels.iloc[0]
pre_soh = (target_labels / first_element)

target_labels1 =result_df5.iloc[:, 1]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)

dyj = dyj.reset_index(drop=True)
maxt = maxt.reset_index(drop=True)
dyj5 = dyj5.reset_index(drop=True)
maxt5 = maxt5.reset_index(drop=True)

zu5 = pd.concat([maxt5, dyj5], axis=1)
scaler = MinMaxScaler()



a=maxt5[:51]
b=maxt5[51:]

c=dyj5[:51]
d=dyj5[51:]

zutr = pd.concat([a, c], axis=1)
zute = pd.concat([b, d], axis=1)

m = pd.DataFrame(scaler.fit_transform(zutr), columns=zutr.columns)
n= pd.DataFrame(scaler.fit_transform(zute), columns=zute.columns)

X_train = m
X_test = n

ql_30 = pre_soh1.quantile(0.7)
y_train =pre_soh1[pre_soh1 >= ql_30]
y_test =pre_soh1[pre_soh1 <= ql_30]

train_Y=y_train
train_Y_array = train_Y.values
train_Y_array = train_Y_array.reshape((train_Y_array.shape[0], 1))

test_Y=y_test
test_Y_array = y_test.values
test_Y_array = test_Y_array.reshape((test_Y_array.shape[0], 1))

train_X=X_train
train_X= train_X.values[:, :, np.newaxis]
test_X=X_test
test_X = test_X.values[:, :, np.newaxis]

from keras.optimizers import Adam
optimizer = Adam(learning_rate=0.001)

input_shape = (2,1)
model = Sequential()
model.add(Conv1D(64, kernel_size=1, strides=3, activation='relu', input_shape=input_shape))
model.add(Dropout(0.1))
model.add(LSTM(64))
model.add(Dropout(0.1))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_X, train_Y_array, epochs=20, batch_size=12,  verbose=1, shuffle = False)

yhat = model.predict(test_X)

plt.plot(test_Y_array, label='Actual SoH', color='r')
plt.plot(yhat,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
#plt.axhline(y=0.8, linestyle='--', color='k', label='age ending')
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()



from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(test_Y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_Y, yhat)
print('Test MAE: %.3f' % mae)

