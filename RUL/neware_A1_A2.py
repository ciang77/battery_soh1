import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'





# A1-A2
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A2/A1_A2_4.csv')
label2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A2/act2.csv', header=None)
label2=label2.iloc[:, 0]* 100
pre12=nca18_8_4.iloc[:, 0]* 100

# A1-A3
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre13=nca18_8_3.iloc[:, 2]* 100
label3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/act3.csv', header=None)
label3=label3.iloc[:, 0]* 100




nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre23=nca18_8_2.iloc[:, 2]* 100

#A3-A2
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A2/A3_A2_9.csv')
pre32=nca18_8_5.iloc[:,2]* 100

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
# 2. 绘图风格参数
# ==========================================
style_cfg = {
    'act_color': '#00429d',  # 真实值颜色 (深蓝)
    'pre_color': '#d62728',  # 预测值颜色 (砖红)
    'marker_size': 8,  # 标记大小
    'line_width': 2,  # 线宽
}


# ==========================================
# 3. 核心绘图函数 (复用动态间隔算法)
# ==========================================
def plot_soh_thesis(y_true, y_pred, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- 动态计算标记间隔 ---
    # 保证每张图上大约只有 12 个标记，避免密集堆叠
    total_len = len(y_true)
    target_markers = 12
    dynamic_interval = max(1, total_len // target_markers)

    # --- 绘制真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='真实值',
             marker='o',
             markevery=dynamic_interval,
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 绘制预测值 ---
    plt.plot(y_pred,
             color=style_cfg['pre_color'],
             linestyle='--',
             linewidth=style_cfg['line_width'],
             label='预测值',
             marker='^',
             markevery=dynamic_interval,
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

    # 标签 (带单位，符合工程论文规范)
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('循环次数 (次)', fontproperties=zh_font)
    from matplotlib.ticker import MaxNLocator
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    # --- 图例设置 ---
    plt.legend(loc='lower left',
               prop=zh_font,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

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
# 4. 批量执行绘图 (Neware/Lab 数据集)
# ==========================================
#
# # --- Task 1: label2 vs pre12 ---
# # 建议保存路径统一整理到您的论文图集文件夹
# plot_soh_thesis(label2, pre12, save_path='D:/desktop/毕业论文图集/RUL/task1.svg')
#
# # --- Task 2: label3 vs pre13 ---
# plot_soh_thesis(label3, pre13, save_path='D:/desktop/毕业论文图集/RUL/task2.svg')
#
# # --- Task 4: label3 vs pre23 ---
# plot_soh_thesis(label3, pre23, save_path='D:/desktop/毕业论文图集/RUL/task4.svg')
#
# # --- Task 6: label2 vs pre32 ---
# plot_soh_thesis(label2, pre32, save_path='D:/desktop/毕业论文图集/RUL/task6.svg')


def plot_soh_tail_aligned(y_true, y_pred, threshold=80, pred_skip=0, save_path=None):
    """
    y_true    : 全部真实值
    y_pred    : 预测值序列
    threshold : SOH 阈值
    pred_skip : 预测值前 pred_skip 个点不显示
    """
    plt.figure(figsize=(8, 6))

    total_len = len(y_true)
    pred_len = len(y_pred) - pred_skip  # 剩余绘制长度
    y_pred_plot = y_pred[pred_skip:]

    # --- 真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='真实值',
             marker='o',
             markevery=max(1, total_len // 12),
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 预测值尾部对齐 ---
    x_pred = np.arange(total_len - pred_len, total_len)
    plt.plot(x_pred,
             y_pred_plot,
             color=style_cfg['pre_color'],
             linestyle='--',
             linewidth=style_cfg['line_width'],
             label='预测值',
             marker='^',
             markevery=max(1, pred_len // 12),
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 阈值横线 ---
    plt.axhline(y=threshold, color='r', linestyle=':', linewidth=1.5, label='失效阈值)')

    # --- 美化 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('循环次数 (次)', fontproperties=zh_font)
    from matplotlib.ticker import MaxNLocator
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    plt.legend(loc='upper right',
               prop=zh_font,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

    plt.tight_layout()

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()

plot_soh_tail_aligned(label2, pre12, threshold=80, pred_skip=100,
                      save_path='D:/desktop/毕业论文图集/RUL/A1_A2.svg')
