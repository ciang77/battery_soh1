import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd

plt.rc('font', family='Times New Roman')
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
B0006, cap6 = load_data('B0006')
B0007, cap7 = load_data('B0007')
selected_columns = [0, 2, 3, 5,8]


cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

cap_series=cvt5.groupby('cycle')['capacity'].max()
soh5=cap_series/cap_series.iloc[0]

volt=cvt5[cvt5['cycle'] == 2].iloc[:, 2]


dyj = cvt5[cvt5['voltage_measured'].between(3.7, 3.89)]

cycle_time_span = (
    dyj
    .groupby('cycle')['Time']
    .agg(lambda x: x.iloc[-1] - x.iloc[0])
    .reset_index(name='time_span')
)
dyj_series=cycle_time_span.iloc[:, 1]
dyj_series = (dyj_series -dyj_series.min()) / (dyj_series.max() - dyj_series.min())

# 峰值温度对应时间
idx = cvt5.groupby('cycle')['temperature_measured'].idxmax()
max_temp_time = cvt5.loc[idx, ['cycle', 'Time']].reset_index(drop=True)
maxt=max_temp_time.iloc[:,1]

maxt = (maxt - maxt.min()) / (maxt.max() - maxt.min())



# 放电时间
last_time = cvt5.groupby('cycle')['Time'].last().reset_index()
last_time=last_time.iloc[:,1]

# 线性相关斜率，时间/电压
def calc_dvdt(df):
    t = df['Time'].values
    v = df['voltage_measured'].values
    a, _ = np.polyfit(t, v, 1)  # 一阶线性回归
    return a

dvdt_cycle = (
    cvt5.groupby('cycle')
        .apply(calc_dvdt)
        .reset_index(name='dv_dt')
)

dvdt=dvdt_cycle.iloc[:,1]



corr1 = dyj_series.corr(soh5, method='pearson')
print(corr1,"等压降时间")
corr2 = maxt.corr(soh5, method='pearson')
print(corr2,"峰值温度对应时间")
corr3 = last_time.corr(soh5, method='pearson')
print(corr3,"放电时间")
corr4 = dvdt.corr(soh5, method='pearson')
print(corr4,"dvdt")



from minepy import MINE

# 初始化 MINE 对象
mine = MINE(alpha=0.4, c=15)


features = {
    "dyj_series": dyj_series,
    "maxt": maxt,
    "last_time": last_time

}

# 循环计算 MIC
for name, feat in features.items():
    mine.compute_score(feat.values, soh5.values)
    print(f"{name} vs SOH: MIC = {mine.mic():.4f}")





print("test")