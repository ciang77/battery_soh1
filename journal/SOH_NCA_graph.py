

import random
import numpy as np

from torch_geometric.nn import global_mean_pool
import argparse
import pandas as pd

from sklearn.metrics import mean_squared_error


import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
plt.rc('font', family='Times New Roman')



##### 导入同济数据

cy8=pd.read_csv('D:/desktop/NCA/CY45-05_1-#8.csv')
cy18=pd.read_csv('D:/desktop/NCA/CY45-05_1-#18.csv')

cy251=pd.read_csv('D:/desktop/NCA/CY25-05_1-#1.csv')
cy17=pd.read_csv('D:/desktop/NCA/CY25-05_1-#17.csv')

cy351=pd.read_csv('D:/desktop/NCA/CY35-05_1-#1.csv')
cy2=pd.read_csv('D:/desktop/NCA/CY35-05_1-#2.csv')

#cy15 = cy15[(cy15['cycle number'] != 220) ]
#cy18 = cy18[(cy18['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]

xj8=cy8.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]

xj251=cy251.iloc[:, selected_columns]
xj17=cy17.iloc[:, selected_columns]

xj351=cy351.iloc[:, selected_columns]
xj2=cy2.iloc[:, selected_columns]

result8 = xj8.groupby('cycle number').last().reset_index()
capacity8 = result8.iloc[:, 3]

result18 = xj18.groupby('cycle number').last().reset_index()
capacity18 = result18.iloc[:, 3]

result251 = xj251.groupby('cycle number').last().reset_index()
capacity251 = result251.iloc[:, 3]

result17 = xj17.groupby('cycle number').last().reset_index()
capacity17 = result17.iloc[:, 3]

result351 = xj351.groupby('cycle number').last().reset_index()
capacity351 = result351.iloc[:, 3]

result2 = xj2.groupby('cycle number').last().reset_index()
capacity2 = result2.iloc[:, 3]

def replace_values_below_threshold(series, threshold=1000):
    # 将 Series 转换为 NumPy 数组
    data = series.values
    repaired_data = np.copy(data)

    # 对小于阈值的点进行修复
    for i, value in enumerate(data):
        if value < threshold:
            # 找到周围的三个值的索引
            neighbors = []
            if i - 1 >= 0:
                neighbors.append(repaired_data[i - 1])
            if i + 1 < len(data):
                neighbors.append(repaired_data[i + 1])
            if i - 2 >= 0:
                neighbors.append(repaired_data[i - 2])
            if i + 2 < len(data):
                neighbors.append(repaired_data[i + 2])

            # 使用周围的三个值的均值代替小于阈值的点
            if neighbors:
                repaired_data[i] = np.mean(neighbors)

    # 将修复后的数据转换回 Series
    repaired_series = pd.Series(repaired_data, index=series.index)

    return repaired_series
capacity351 = replace_values_below_threshold(capacity351)
capacity2 = replace_values_below_threshold(capacity2)

capacity8 = replace_values_below_threshold(capacity8)
capacity18 = replace_values_below_threshold(capacity18)

capacity8=capacity8/1000
soh8=capacity8/capacity8.iloc[0]
soh8=soh8 * 100

# capacity18
capacity18 = capacity18 / 1000
soh18 = capacity18 / capacity18.iloc[0]
soh18 = soh18 * 100

# capacity251
capacity251 = capacity251 / 1000
soh251 = capacity251 / capacity251.iloc[0]
soh251 = soh251 * 100

# capacity17
capacity17 = capacity17 / 1000
soh17 = capacity17 / capacity17.iloc[0]
soh17 = soh17 * 100

# capacity351
capacity351 = capacity351 / 1000
soh351 = capacity351 / capacity351.iloc[0]
soh351 = soh351 * 100

# capacity2
capacity2 = capacity2 / 1000
soh2 = capacity2 / capacity2.iloc[0]
soh2 = soh2 * 100

import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager

# ---------- 全局风格 ----------
# config = {
#     "font.family": 'serif',
#     "font.serif": ['Times New Roman'],
#     "mathtext.fontset": 'stix',
#     "axes.unicode_minus": False,
#     "xtick.labelsize": 20,
#     "ytick.labelsize": 20,
# }
# rcParams.update(config)
#
# # 中文字体
# zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)
#
# # ---------- 绘图 ----------
# plt.figure(figsize=(8, 6))
#
# # CY25-05 系列（红色组）
# plt.plot(soh251, '#EE6F68', label='CY25-05_1-#1', linewidth=2)  # 主色
# plt.plot(soh17,  '#F4A6A1', label='CY25-05_1-#17', linewidth=2)  # 辅色
#
# # CY35-05 系列（橙色组）
# plt.plot(soh351, '#DD8452', label='CY35-05_1-#1', linewidth=2)  # 主色
# plt.plot(soh2,   '#F0B38C', label='CY35-05_1-#2', linewidth=2)  # 辅色
#
# # CY45-05 系列（蓝色组）
# plt.plot(soh8,   '#64C9D4', label='CY45-05_1-#8', linewidth=2)   # 主色
# plt.plot(soh18,  '#9ED8E6', label='CY45-05_1-#18', linewidth=2)  # 辅色
#
# # 坐标轴
# plt.ylabel('SOH (%)', fontsize=20)
# plt.xlabel('循环次数 (次)', fontproperties=zh_font)
#
# # 刻度
# plt.xticks(fontsize=20, fontproperties=zh_font)
# plt.yticks(fontsize=20)
#
# # 图例
# plt.legend(loc='upper right', fontsize=20, framealpha=0,
#            handlelength=1, handleheight=1)
#
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/毕业论文图集/nca_soh.svg', dpi=300, bbox_inches='tight')
# plt.tight_layout()
# plt.show()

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

# 中文字体加载 (用于X轴标签)
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 核心绘图配置 (手动精选配色与符号)
# ==========================================
# 采用 Nature 期刊常用的高对比度配色方案
custom_colors = [
    '#E64B35',  # 朱红 (Vermilion) - 醒目
    '#4DBBD5',  # 天蓝 (Sky Blue) - 清晰
    '#00A087',  # 青绿 (Teal) - 稳重
    '#3C5488',  # 深蓝 (Dark Blue) - 深邃
    '#F39B7F',  # 桃红 (Peach) - 柔和对比
    '#8491B8'  # 灰蓝 (Periwinkle) - 辅助对比
]

# 6种高辨识度几何符号
custom_markers = ['s', 'o', '^', 'v', 'D', 'p']
# s=方, o=圆, ^=上三角, v=下三角, D=菱形, p=五边形

# 将变量映射到配置中
# 请确保以下 data 对应的变量名在您的环境中已存在
lines_config = [
    {'data': soh251, 'label': 'CY25-05_1-#1', 'c': custom_colors[0], 'm': custom_markers[0]},
    {'data': soh17, 'label': 'CY25-05_1-#17', 'c': custom_colors[1], 'm': custom_markers[1]},
    {'data': soh351, 'label': 'CY35-05_1-#1', 'c': custom_colors[2], 'm': custom_markers[2]},
    {'data': soh2, 'label': 'CY35-05_1-#2', 'c': custom_colors[3], 'm': custom_markers[3]},
    {'data': soh8, 'label': 'CY45-05_1-#8', 'c': custom_colors[4], 'm': custom_markers[4]},
    {'data': soh18, 'label': 'CY45-05_1-#18', 'c': custom_colors[5], 'm': custom_markers[5]},
]

common_style = {
    'linewidth': 2,
    'markersize': 8,
    'markeredgewidth': 1.5,
    'markerfacecolor': 'white',  # 镂空效果 (Hollow markers)
    'target_markers': 12  # 每条线期望显示的标记数量 (防止堆叠)
}

# ==========================================
# 3. 绘图执行
# ==========================================
plt.figure(figsize=(8, 6))

for item in lines_config:
    data = item['data']

    # --- 动态计算标记间隔 ---
    # 核心算法：无论数据点多少，每条线只显示约 12 个符号
    total_len = len(data)
    dynamic_interval = max(1, total_len // common_style['target_markers'])

    plt.plot(data,
             color=item['c'],
             label=item['label'],
             marker=item['m'],
             linewidth=common_style['linewidth'],
             linestyle='-',  # 统一使用实线，简洁大方
             markevery=dynamic_interval,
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

# 图例设置 (双列显示)
plt.legend(loc='upper right',
           fontsize=14,  # 字体适中，避免遮挡
           ncol=2,  # 分两列，布局更紧凑
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()

# ==========================================
# 5. 保存与显示
# ==========================================
save_path = 'D:/desktop/毕业论文图集/nca_soh.svg'
directory = os.path.dirname(save_path)
if directory and not os.path.exists(directory):
    os.makedirs(directory)

plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()