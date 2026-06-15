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
selected_columns = [0, 2, 4,3, 5,8]



cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]



cycle177 = cvt5[cvt5['cycle'] ==40]
cycle177 = cycle177.reset_index(drop=True)
current177 = cycle177.iloc[:, 2]
voltage177 = cycle177.iloc[:, 3]
temp177 = cycle177.iloc[:, 4]

cycle377 = cvt5[cvt5['cycle'] == 60]
cycle377 = cycle377.reset_index(drop=True)
current377 = cycle377.iloc[:,2]
voltage377 = cycle377.iloc[:, 3]
temp377 = cycle377.iloc[:, 4]

cycle577 = cvt5[cvt5['cycle'] == 80]
cycle577 = cycle577.reset_index(drop=True)
current577 = cycle577.iloc[:, 2]
voltage577 = cycle577.iloc[:, 3]
temp577 = cycle577.iloc[:, 4]


cycle777 = cvt5[cvt5['cycle'] == 100]
cycle777 = cycle777.reset_index(drop=True)
current777 = cycle777.iloc[:, 2]
voltage777 = cycle777.iloc[:, 3]
temp777 = cycle777.iloc[:, 4]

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






import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager

# ==========================================
# 全局样式
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
}
rcParams.update(config)

# 中文字体（宋体）
zh_font = font_manager.FontProperties(
    fname="C:/Windows/Fonts/simsun.ttc",
    size=20
)

# ==========================================
# 绘图辅助参数
# ==========================================
common_cfg = {
    'line_width': 2,
    'marker_size': 6,
    'target_markers': 10  # 每条线上显示的 marker 数量
}

# 辅助函数：计算 marker 显示间隔
def get_markevery(data):
    return max(1, len(data) // common_cfg['target_markers'])

import os
import matplotlib.pyplot as plt

# ==========================================
# 通用样式（按 B0005 / B0006 / B0007 / B0018 风格）
# ==========================================
styles = {
    'Cycle 40': {
        'color': '#ff7f0e',
        'marker': 's',
        'label': 'Cycle 40'
    },
    'Cycle 60': {
        'color': '#2ca02c',
        'marker': 'o',
        'label': 'Cycle 60'
    },
    'Cycle 80': {
        'color': '#9467bd',
        'marker': '^',
        'label': 'Cycle 80'
    },
    'Cycle 100': {
        'color': '#1f77b4',
        'marker': 'D',
        'label': 'Cycle 100'
    }
}

common_cfg = {
    'line_width': 2,
    'marker_size': 8,
    'target_markers': 12
}


# ==========================================
# 通用辅助函数
# ==========================================
def get_interval(data):
    return max(1, len(data) // common_cfg['target_markers'])


def draw_curve(data, key, zorder):
    plt.plot(
        data,
        color=styles[key]['color'],
        linestyle='-',
        linewidth=common_cfg['line_width'],
        label=styles[key]['label'],
        marker=styles[key]['marker'],
        markevery=get_interval(data),
        markersize=common_cfg['marker_size'],
        markerfacecolor='white',   # 镂空效果
        markeredgewidth=1.5,
        zorder=zorder
    )


def save_figure(save_path):
    directory = os.path.dirname(save_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Image saved to: {save_path}")


# ==========================================
# 电压曲线
# ==========================================
plt.figure(figsize=(8, 6))

draw_curve(voltage177, 'Cycle 40', 5)
draw_curve(voltage377, 'Cycle 60', 6)
draw_curve(voltage577, 'Cycle 80', 7)
draw_curve(voltage777, 'Cycle 100', 8)

plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

plt.ylabel('Voltage (V)', fontsize=20)
plt.xlabel('Sampling Points', fontsize=20)

plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.tick_params(axis='both', which='major', direction='in', width=1, length=5, labelsize=20)

plt.legend(loc='lower left',
           fontsize=20,
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
save_figure('D:/desktop/double prediction model/voltage_nasa.svg')
plt.show()


# ==========================================
# 温度曲线
# ==========================================
plt.figure(figsize=(8, 6))

draw_curve(temp177, 'Cycle 40', 5)
draw_curve(temp377, 'Cycle 60', 6)
draw_curve(temp577, 'Cycle 80', 7)
draw_curve(temp777, 'Cycle 100', 8)

plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

plt.ylabel('Temperature (°C)', fontsize=20)
plt.xlabel('Sampling Points', fontsize=20)

plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.tick_params(axis='both', which='major', direction='in', width=1, length=5, labelsize=20)

plt.legend(loc='lower right',
           fontsize=20,
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
save_figure('D:/desktop/double prediction model/temp_nasa.svg')
plt.show()


# ==========================================
# 电流曲线
# ==========================================
plt.figure(figsize=(8, 6))

draw_curve(current177, 'Cycle 40', 5)
draw_curve(current377, 'Cycle 60', 6)
draw_curve(current577, 'Cycle 80', 7)
draw_curve(current777, 'Cycle 100', 8)

plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

plt.ylabel('Current (A)', fontsize=20)
plt.xlabel('Sampling Points', fontsize=20)

plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.tick_params(axis='both', which='major', direction='in', width=1, length=5, labelsize=20)

plt.legend(loc='upper center',
           fontsize=20,
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
save_figure('D:/desktop/double prediction model/current_nasa.svg')
plt.show()