import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
channel2=pd.read_csv('D:/desktop/lab_data/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
channel4=pd.read_csv('D:/desktop/lab_data/ch4.csv', encoding='gbk')
channel5=pd.read_csv('D:/desktop/lab_data/ch5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab_data/ch6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab_data/ch8.csv', encoding='gbk')


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)


cap6=channel6[channel6['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(392)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)


cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)

selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]
cvt3 = cap6.iloc[:, selected_columns]
cvt4 = cap8.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]
v3= cvt3[(cvt3['电流(A)'] > 0)]
v4= cvt4[ (cvt4['电流(A)'] > 0)]


def time_to_seconds(time_str):
    hours, minutes, seconds = map(int, time_str.split(':'))
    return hours * 3600 + minutes * 60 + seconds

# 获取第三列 (time列)
time_column = v1.iloc[:, 1]
seconds_column = time_column.apply(time_to_seconds)
v1.iloc[:, 1] = seconds_column

time_column2 = v2.iloc[:, 1]
seconds_column2 = time_column2.apply(time_to_seconds)
v2.iloc[:, 1] = seconds_column2

time_column3 = v3.iloc[:, 1]
seconds_column3 = time_column3.apply(time_to_seconds)
v3.iloc[:, 1] = seconds_column3

time_column4 = v4.iloc[:, 1]
seconds_column4 = time_column4.apply(time_to_seconds)
v4.iloc[:, 1] = seconds_column4



last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:,1]

last_v3 = v3.groupby('循环号').last().reset_index()
last_vt3= last_v3.iloc[:,1]

last_v4 = v4.groupby('循环号').last().reset_index()
last_vt4= last_v4.iloc[:,1]

import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# ==========================================
# 1. 全局绘图参数
# ==========================================
rcParams['font.family'] = 'Times New Roman'
rcParams['mathtext.fontset'] = 'stix'
rcParams['axes.linewidth'] = 1
rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'

zh_font = FontProperties(fname='C:/Windows/Fonts/simsun.ttc')

# 统一论文配色（与前两个数据集一致）
custom_colors = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2']

# ==========================================
# 2. KDE函数（稳定论文版）
# ==========================================
def plot_kde(ax, data, label, color,
             bw_method='scott',
             cut=3,
             gridsize=1000,
             fill_alpha=0.20):

    # 强制转 float + 清洗
    data = np.asarray(data, dtype=np.float64)
    data = data[np.isfinite(data)]

    if len(data) < 2:
        raise ValueError(f"{label} 数据量不足，无法做KDE")

    kde = gaussian_kde(data, bw_method=bw_method)

    std = np.std(data, ddof=1)
    bandwidth = kde.factor * std

    x_min = data.min() - cut * bandwidth
    x_max = data.max() + cut * bandwidth

    x_vals = np.linspace(x_min, x_max, gridsize)
    y_vals = kde(x_vals)

    ax.plot(x_vals,
            y_vals,
            color=color,
            linewidth=2,
            label=label)

    ax.fill_between(x_vals,
                    y_vals,
                    color=color,
                    alpha=fill_alpha)

    return x_min, x_max


def minmax_norm(s):
    s = pd.Series(s).astype(float)
    return (s - s.min()) / (s.max() - s.min())

# 对四个Series归一化
last_vt1_n = minmax_norm(last_vt1)
last_vt2_n = minmax_norm(last_vt2)
last_vt3_n = minmax_norm(last_vt3)
last_vt4_n = minmax_norm(last_vt4)

# ==========================================
# 3. 数据
# ==========================================
dyj_list = [last_vt1, last_vt2, last_vt3, last_vt4]
labels = ['A1', 'A2', 'A3', 'A4']


print("cvt1 columns:", cvt1.columns.tolist())
print("cvt2 columns:", cvt2.columns.tolist())
print("cvt3 columns:", cvt3.columns.tolist())
print("cvt4 columns:", cvt4.columns.tolist())

print("last_v1 col1 name:", last_v1.columns[1])
print("last_v2 col1 name:", last_v2.columns[1])
print("last_v3 col1 name:", last_v3.columns[1])
print("last_v4 col1 name:", last_v4.columns[1])
# ==========================================
# 4. 绘图
# ==========================================
fig, ax = plt.subplots(figsize=(8, 6))

xmins = []
xmaxs = []

for data, label, color in zip(dyj_list, labels, custom_colors):
    xmin, xmax = plot_kde(ax,
                          data,
                          label,
                          color,
                          bw_method='scott',
                          cut=3)
    xmins.append(xmin)
    xmaxs.append(xmax)

# 统一横轴范围（保证曲线不被截断）
ax.set_xlim(min(xmins), max(xmaxs))

# ==========================================
# 5. 美化
# ==========================================
ax.set_xlabel('Feature Value',  fontsize=20)
ax.set_ylabel('Density', fontsize=20)

ax.tick_params(axis='both',
               which='major',
               labelsize=18,
               width=1,
               length=5)

ax.grid(True, linestyle='--', alpha=0.4)

ax.legend(loc='upper right',
          fontsize=14,
          frameon=True,
          facecolor='white',
          edgecolor='black')

plt.tight_layout()

plt.savefig('D:/desktop/midu_neware_dyj.svg',
            dpi=600,
            bbox_inches='tight')

plt.show()