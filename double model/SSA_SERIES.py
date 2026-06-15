import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd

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
B0018, cap18 = load_data('B0018')
selected_columns = [0, 2, 3, 5,8]


cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]
cvt18 = B0018.iloc[:, selected_columns]

cap_series5=cvt5.groupby('cycle')['capacity'].max()
soh5=cap_series5/cap_series5.iloc[0]
soh5=soh5 * 100

cap_series6=cvt6.groupby('cycle')['capacity'].max()
soh6=cap_series6/cap_series6.iloc[0]
soh6=soh6 * 100

cap_series7=cvt7.groupby('cycle')['capacity'].max()
soh7=cap_series7/cap_series7.iloc[0]
soh7=soh7 * 100

cap_series18=cvt18.groupby('cycle')['capacity'].max()
soh18=cap_series18/cap_series18.iloc[0]
soh18=soh18 * 100



import numpy as np
import matplotlib.pyplot as plt


def diagonal_averaging(X):
    """
    对矩阵进行对角平均，将矩阵重构为一维序列
    """
    L, K = X.shape
    N = L + K - 1
    y = np.zeros(N)
    counts = np.zeros(N)

    for i in range(L):
        for j in range(K):
            y[i + j] += X[i, j]
            counts[i + j] += 1

    return y / counts


def ssa_decompose(series, window):
    """
    SSA分解
    参数：
        series: 一维序列
        window: 窗口长度
    返回：
        components: 每个分量重构后得到的一维序列列表
        s: 奇异值
    """
    series = np.asarray(series, dtype=float).reshape(-1)
    N = len(series)
    L = window
    K = N - L + 1

    if L < 2 or L > N:
        raise ValueError("window 必须满足 2 <= window <= len(series)")

    # 1. 构造轨迹矩阵
    X = np.column_stack([series[i:i + L] for i in range(K)])

    # 2. 奇异值分解
    U, s, VT = np.linalg.svd(X, full_matrices=False)

    # 3. 每个奇异分量重构
    components = []
    for i in range(len(s)):
        Xi = s[i] * np.outer(U[:, i], VT[i, :])
        comp = diagonal_averaging(Xi)
        components.append(comp)

    return components, s


def ssa_split(series, window=42, trend_rank=2):
    """
    将序列分为低频趋势项和高频波动项
    参数：
        series: 输入序列
        window: SSA窗口长度
        trend_rank: 前几个分量作为趋势项
    返回：
        trend: 低频趋势项
        fluctuation: 高频波动项
        s: 奇异值
        components: 所有重构分量
    """
    components, s = ssa_decompose(series, window)

    trend = np.sum(components[:trend_rank], axis=0)
    fluctuation = np.sum(components[trend_rank:], axis=0)

    return trend, fluctuation, s, components


# =========================
# 你的原始序列变量：soh7
# =========================
# 这里默认 soh7 已经存在
# 例如：
# soh7 = df["SOH"].values
# 或者 soh7 = your_series

soh7 = np.asarray(soh7, dtype=float).reshape(-1)

# =========================
# 参数设置
# =========================
window = 42       # 对168个点，42是一个比较稳妥的初始值
trend_rank = 2    # 前2个分量作为低频趋势项

# =========================
# SSA分解
# =========================
trend, fluctuation, singular_values, components = ssa_split(
    soh7,
    window=window,
    trend_rank=trend_rank
)

# =========================
# 绘图
# =========================
plt.figure(figsize=(10, 6))
plt.plot(soh7, label='Original SOH')
plt.plot(trend, label='Low-frequency Trend')
plt.plot(fluctuation, label='High-frequency Fluctuation')
plt.xlabel('Cycle')
plt.ylabel('SOH')
plt.title('SSA Decomposition of soh7')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# 输出前10个奇异值
# =========================
print("前10个奇异值：")
print(np.round(singular_values[:10], 6))