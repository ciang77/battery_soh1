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

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
import os

# ==========================================
# 1. 全局样式配置
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],  # 英文/数字字体
    "mathtext.fontset": 'stix',  # 公式字体
    "axes.unicode_minus": False,  # 负号修正
    "xtick.labelsize": 20,  # 刻度字号
    "ytick.labelsize": 20,
}
rcParams.update(config)

# 中文字体加载
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 绘图风格参数 (三曲线专用配色)
# ==========================================
# 选取了对比度极高的三种颜色，且不与之前的蓝红重复
import os
import matplotlib.pyplot as plt

styles = {
    'B0005': {
        'color': '#ff7f0e',   # 亮橙色
        'marker': 's',        # 正方形
        'label': 'B0005'
    },
    'B0006': {
        'color': '#2ca02c',   # 森林绿
        'marker': 'o',        # 圆形
        'label': 'B0006'
    },
    'B0007': {
        'color': '#9467bd',   # 紫色
        'marker': '^',        # 三角形
        'label': 'B0007'
    },
    'B0018': {
        'color': '#1f77b4',   # 蓝色
        'marker': 'D',        # 菱形
        'label': 'B0018'
    }
}

common_cfg = {
    'line_width': 2,
    'marker_size': 8,
    'target_markers': 12   # 每条线上期望显示的标记数量
}


# ==========================================
# 3. 绘图执行
# ==========================================
def plot_four_curves(data5, data6, data7, data18, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- 辅助函数：计算动态间隔 ---
    def get_interval(data):
        return max(1, len(data) // common_cfg['target_markers'])

    # --- 统一绘图函数 ---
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

    # --- 绘制四条曲线 ---
    draw_curve(data5, 'B0005', 5)
    draw_curve(data6, 'B0006', 6)
    draw_curve(data7, 'B0007', 7)
    draw_curve(data18, 'B0018', 8)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)

    # 刻度朝内
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    # --- 图例设置 ---
    plt.legend(
        loc='lower left',
        fontsize=20,
        frameon=True,
        facecolor='white',
        framealpha=1.0,
        edgecolor='black',
        handlelength=2
    )

    plt.tight_layout()

    # --- 保存 ---
    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()


# ==========================================
# 4. 执行调用
# ==========================================
# 请确保 soh5, soh6, soh7, soh18 变量在您的环境中已定义
plot_four_curves(
    soh5, soh6, soh7, soh18,
    save_path='D:/desktop/double prediction model/nasa_soh.svg'
)




