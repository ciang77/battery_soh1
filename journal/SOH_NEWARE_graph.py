import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'
#
channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
# channel2=pd.read_csv('D:/desktop/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
# channel4=pd.read_csv('D:/desktop/ch4.csv', encoding='gbk')
# channel5=pd.read_csv('D:/desktop/ch5.csv', encoding='gbk')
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
A1=soh1*100

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)
A2=soh3 * 100

cap6=channel7[channel7['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(354)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)
A3=soh6*100


cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)
A4=soh8 * 100


import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
import os

# ==========================================
# 1. 全局样式配置 (学位论文标准)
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

# 中文字体加载 (用于X轴标签)
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 绘图配置 (Nature 风格配色 + 几何符号)
# ==========================================
# 使用 Nature 期刊经典的红蓝对比色
common_style = {
    'linewidth': 2,
    'markersize': 8,
    'markeredgewidth': 1.5,
    'markerfacecolor': 'white',  # 镂空效果
    'target_markers': 12  # 每条线显示的标记数量
}

lines_config = [
    {
        'data': A1,
        'label': 'A1',
        'color': '#ff7f0e',  # 橙色（已有）
        'marker': 'o'        # 圆形
    },
    {
        'data': A2,
        'label': 'A2',
        'color': '#9467bd',  # 紫色（已有）
        'marker': 's'        # 正方形
    },
    {
        'data': A3,
        'label': 'A3',
        'color': '#2ca02c',  # 深绿色（稳重，常用于对照）
        'marker': '^'        # 上三角
    },
    {
        'data': A4,
        'label': 'A4',
        'color': '#1f77b4',  # 深蓝色（学术图中非常常用）
        'marker': 'D'        # 菱形
    }
]


# ==========================================
# 3. 绘图执行
# ==========================================
plt.figure(figsize=(8, 6))

for item in lines_config:
    data = item['data']

    # --- 动态计算标记间隔 ---
    # 算法：数据总长 / 目标标记数 = 间隔
    total_len = len(data)
    dynamic_interval = max(1, total_len // common_style['target_markers'])

    plt.plot(data,
             color=item['color'],
             label=item['label'],
             marker=item['marker'],
             linewidth=common_style['linewidth'],
             linestyle='-',  # 均为实线
             markevery=dynamic_interval,  # 动态间隔
             markersize=common_style['markersize'],
             markerfacecolor=common_style['markerfacecolor'],
             markeredgewidth=common_style['markeredgewidth'])

# ==========================================
# 4. 坐标轴与美化
# ==========================================
plt.ylabel('SOH (%)', fontsize=20)
plt.xlabel('Cycle', fontsize=20)

# 刻度朝内 (Inward ticks)
plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

# 网格线 (Grid)
plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

# 图例设置
plt.legend(loc='lower left',  # 保持您要求的左下角
           fontsize=20,
           frameon=True,  # 显示图例边框
           facecolor='white',  # 白底
           framealpha=1.0,  # 不透明 (防止遮挡后方线条)
           edgecolor='black',  # 黑色边框
           handlelength=2)

plt.tight_layout()

# ==========================================
# 5. 保存与显示
# ==========================================
save_path = 'D:/desktop/毕业论文图集/neware_soh.svg'
directory = os.path.dirname(save_path)
if directory and not os.path.exists(directory):
    os.makedirs(directory)

plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
