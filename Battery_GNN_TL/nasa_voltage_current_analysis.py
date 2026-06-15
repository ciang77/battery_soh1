
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
plt.rc('font', family='Times New Roman')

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

B0007,cap= load_data('B0005')



selected_columns = [0,2,3,5,8]
cvt=B0007.iloc[:, selected_columns]


cycle1 = cvt[cvt['cycle'] ==1]

temp=cycle1.iloc[:, 3]
volt=cycle1.iloc[:, 2]
time=cycle1.iloc[:, 4]

fig, ax1 = plt.subplots(figsize=(8, 6))

# Plot Voltage data on the left y-axis
ax1.plot(time, volt, 'b', label='Voltage', linewidth=2)
ax1.set_xlabel('Time (s)', fontsize=30)
ax1.set_ylabel('Voltage', fontsize=30)
ax1.tick_params(axis='y', labelsize=30)
ax1.tick_params(axis='x', labelsize=30)

# Set the y-axis to have more dense ticks for voltage
ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # Major ticks
ax1.yaxis.set_minor_locator(plt.MaxNLocator(nbins=14))  # Minor ticks

# Create the second y-axis for Temperature
ax2 = ax1.twinx()
ax2.plot(time, temp, 'r', label='Temperature', linewidth=2)
ax2.set_ylabel('Temperature', fontsize=30)
ax2.tick_params(axis='y', labelsize=30)
ax2.tick_params(axis='x', labelsize=30)

# Set the y-axis to have more dense ticks for temperature
ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # Major ticks
ax2.yaxis.set_minor_locator(plt.MaxNLocator(nbins=14))  # Minor ticks

# Add legends
ax2.legend(loc='upper left', fontsize=30, framealpha=0, handlelength=1, handleheight=1, bbox_to_anchor=(0.2, 1.0))
ax1.legend(loc='upper left', fontsize=30, framealpha=0, handlelength=1, handleheight=1, bbox_to_anchor=(0.2, 0.9))
# Adjust layout to avoid overlap
plt.tight_layout()
# plt.savefig('D:/desktop/nasa_data_analysis1.svg', dpi=300, bbox_inches='tight')
plt.show()
