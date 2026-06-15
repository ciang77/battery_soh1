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


# ==========================================
# 电压曲线
# ==========================================
plt.figure(figsize=(8, 6))
plt.plot(voltage177, color='#EE6F68', label='Cycle 40', linewidth=common_cfg['line_width'],
         marker='o', markevery=get_markevery(voltage177), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(voltage377, color='#DD8452', label='Cycle 60', linewidth=common_cfg['line_width'],
         marker='s', markevery=get_markevery(voltage377), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(voltage577, color='#64C9D4', label='Cycle 80', linewidth=common_cfg['line_width'],
         marker='^', markevery=get_markevery(voltage577), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(voltage777, color='#A55BA4', label='Cycle 100', linewidth=common_cfg['line_width'],
         marker='v', markevery=get_markevery(voltage777), markersize=common_cfg['marker_size'], markerfacecolor='white')

plt.ylabel('Voltage',  fontsize=20)
plt.xlabel('Sampling Points',  fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)

plt.tight_layout()
plt.savefig('D:/desktop/毕业论文图集/voltage_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()


# ==========================================
# 温度曲线
# ==========================================
plt.figure(figsize=(8, 6))
plt.plot(temp177, color='#EE6F68', label='Cycle 40', linewidth=common_cfg['line_width'],
         marker='o', markevery=get_markevery(temp177), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(temp377, color='#DD8452', label='Cycle 60', linewidth=common_cfg['line_width'],
         marker='s', markevery=get_markevery(temp377), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(temp577, color='#64C9D4', label='Cycle 80', linewidth=common_cfg['line_width'],
         marker='^', markevery=get_markevery(temp577), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(temp777, color='#A55BA4', label='Cycle 100', linewidth=common_cfg['line_width'],
         marker='v', markevery=get_markevery(temp777), markersize=common_cfg['marker_size'], markerfacecolor='white')

plt.ylabel('Temperature',  fontsize=20)
plt.xlabel('Sampling Points',  fontsize=20)
plt.legend(loc='lower right', fontsize=20, framealpha=0, handlelength=1, handleheight=1)

plt.tight_layout()
plt.savefig('D:/desktop/毕业论文图集/temp_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()


# ==========================================
# 电流曲线
# ==========================================
plt.figure(figsize=(8, 6))
plt.plot(current177, color='#EE6F68', label='Cycle 40', linewidth=common_cfg['line_width'],
         marker='o', markevery=get_markevery(current177), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(current377, color='#DD8452', label='Cycle 60', linewidth=common_cfg['line_width'],
         marker='s', markevery=get_markevery(current377), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(current577, color='#64C9D4', label='Cycle 80', linewidth=common_cfg['line_width'],
         marker='^', markevery=get_markevery(current577), markersize=common_cfg['marker_size'], markerfacecolor='white')
plt.plot(current777, color='#A55BA4', label='Cycle 100', linewidth=common_cfg['line_width'],
         marker='v', markevery=get_markevery(current777), markersize=common_cfg['marker_size'], markerfacecolor='white')

plt.ylabel('Current',  fontsize=20)
plt.xlabel('Sampling Points',  fontsize=20)

plt.legend(loc='upper center', fontsize=20, framealpha=0, handlelength=1, handleheight=1)

plt.tight_layout()
plt.savefig('D:/desktop/毕业论文图集/current_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()
