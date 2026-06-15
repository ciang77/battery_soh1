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


    return [dataset_df, capacity_data_df]
from sklearn.preprocessing import MinMaxScaler
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()
B0005, cap5 = load_data('B0005')

selected_columns = [0, 2, 3,4, 5,8]


cvt=B0005.iloc[:, selected_columns]
df = pd.DataFrame(cvt)


# 加入高斯噪声
sigma_low = 0.02


# 电压噪声
noise_v = np.random.normal(0, sigma_low, len(df['voltage_measured']))
df['voltage_noisy'] = df['voltage_measured'] + noise_v

# 电流噪声（建议单独设置标准差）
noise_i = np.random.normal(0, sigma_low, len(df['current_measured']))
df['current_noisy'] = df['current_measured'] + noise_i

# 温度噪声（建议更小）
noise_t = np.random.normal(0, sigma_low, len(df['temperature_measured']))
df['temperature_noisy'] = df['temperature_measured'] + noise_t

df_cycle = df[(df['cycle'] >= 1) & (df['cycle'] <=20)]
temp=df_cycle.iloc[:,8]
curr=df_cycle.iloc[:,7]
volt=df_cycle.iloc[:,6]

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
from sklearn.neighbors import LocalOutlierFactor
import os


def detect_and_repair_daily(series, n_neighbors=None, contamination=0.05, param_name=''):
    """
    异常检测 + 修复
    异常判定：LOF + 物理边界 + 变化率
    """
    series_clean = series.dropna()
    n_neighbors = n_neighbors or max(2, min(20, len(series_clean)//2))

    # LOF 检测
    anomaly_lof = pd.Series([], dtype=float)
    if len(series_clean) >= n_neighbors:
        values = series_clean.values.reshape(-1, 1)
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination = min(0.1, max(0.01, 20/len(series_clean)))
)
        y_pred = lof.fit_predict(values)
        anomaly_lof = series_clean[y_pred == -1]

    # 物理边界检测
    if param_name == 'temp':
        anomaly_phys = series_clean[(series_clean < 23.5) | (series_clean > 39.3)]

    elif param_name == 'curr':
        anomaly_phys = series_clean[(series_clean < -2.10) | (series_clean > 0.06)]

    elif param_name == 'volt':
        anomaly_phys = series_clean[(series_clean < 2.60) | (series_clean > 4.225)]

    else:
        anomaly_phys = pd.Series([], dtype=float)

    # 变化率检测（可选，标记连续大跳变）
    diff = series_clean.diff().abs()
    threshold = diff.mean() + 3*diff.std()  # 可调节
    anomaly_jump = series_clean[diff > threshold]

    # 合并异常点
    anomaly_series = pd.concat([anomaly_lof, anomaly_phys, anomaly_jump]).sort_index()
    anomaly_series = anomaly_series[~anomaly_series.index.duplicated(keep='first')]

    # 修复
    repaired_series = series_clean.copy()
    repaired_series[repaired_series.index.isin(anomaly_series.index)] = pd.NA
    repaired_series = repaired_series.ffill().bfill()
    # repaired_series = repaired_series.rolling(3, min_periods=1, center=True).mean()

    # 再加一次物理边界限制，保证修复后合法
    if param_name == 'temp':
        repaired_series = repaired_series.clip(23.5, 39.3)
    elif param_name == 'curr':
        repaired_series = repaired_series.clip(-2.10, 0.06)
    elif param_name == 'volt':
        repaired_series = repaired_series.clip(2.60, 4.225)

    return series_clean, anomaly_series, repaired_series


clean_temp, anomaly_temp, repaired_temp = detect_and_repair_daily(
    temp,
    param_name='temp'
)

clean_curr, anomaly_curr, repaired_curr = detect_and_repair_daily(
    curr,
    param_name='curr'
)

clean_volt, anomaly_volt, repaired_volt = detect_and_repair_daily(
    volt,
    param_name='volt'
)
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
import numpy as np

# ================================
# 全局样式（SCI 英文）
# ================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
}
rcParams.update(config)

# 中文宋体
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

common_cfg = {'line_width': 2}

# 论文友好配色
colors = {
    'original': '#6B8FB5',   # desaturated steel blue
    'repaired': '#C44E52'    # muted brick red
}



# ================================
# 单变量绘图函数（独立 Figure）
# ================================
def plot_single_variable(original,
                         repaired,
                         ylabel='',
                         save_path=None):

    original = original.reset_index(drop=True)
    repaired = repaired.reset_index(drop=True)

    x = np.arange(len(original))

    plt.figure(figsize=(12,8))

    # 原始曲线（蓝色虚线）
    plt.plot(x, original.values,
             label='Original',
             color=colors['original'],
             linewidth=common_cfg['line_width'],
             linestyle='--',
             alpha=0.85)

    # 修复曲线（绿色实线）
    plt.plot(x, repaired.values,
             label='Repaired',
             color=colors['repaired'],
             linewidth=common_cfg['line_width']+0.5,
             linestyle='-')

    # 坐标轴
    plt.xlabel('Sampling Points', fontsize=20,)
    plt.ylabel(ylabel, fontsize=20,)

    # tick inward
    plt.tick_params(direction='in', length=5, width=1)

    # 图例（宋体）


    plt.grid(True, linestyle='--', alpha=0.3)

    y_min, y_max = min(original.min(), repaired.min()), max(original.max(), repaired.max())
    y_range = y_max - y_min
    plt.ylim(y_min - 0.15 * y_range)  # 上下各留5%空白


    # 图例放右上角外侧
    # 图例放右上角外侧
    plt.legend(['Original', 'Repaired'],
                 # 中文字体
               fontsize=20,  # 调小字体
               frameon=False,  # 去掉边框
               loc='lower right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"Saved → {save_path}")

    plt.show()


# ================================
# 三张独立图
# ================================

plot_single_variable(
    clean_temp,
    repaired_temp,
    ylabel='Temperature',
    save_path='D:/desktop/毕业论文图集/prepare/temp_clean_low.svg'
)

plot_single_variable(
    clean_curr,
    repaired_curr,
    ylabel='Current',
    save_path='D:/desktop/毕业论文图集/prepare/curr_clean_low.svg'
)

plot_single_variable(
    clean_volt,
    repaired_volt,
    ylabel='Voltage',
    save_path='D:/desktop/毕业论文图集/prepare/volt_clean_low.svg'
)
