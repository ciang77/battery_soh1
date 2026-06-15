import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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






label17=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/act17.csv', header=None)
label1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/act1.csv', header=None)
label2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/act2.csv', header=None)
label351=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/act1.csv', header=None)
label18=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/act18.csv', header=None)
label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/act8.csv', header=None)


label1  = label1.iloc[:, 0] * 100
label2  = label2.iloc[:, 0] * 100
label18 = label18.iloc[:, 0] * 100


# 25摄氏度   #1
# 35摄氏度   #2
# 45摄氏度   #18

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
             label='Actual',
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
             label='Prediction',
             marker='^',
             markevery=max(1, pred_len // 12),
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 阈值横线 ---
    plt.axhline(y=threshold, color='r', linestyle=':', linewidth=1.5, label='Threshold')

    # --- 美化 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)
    from matplotlib.ticker import MaxNLocator
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    plt.legend(loc='upper right',
               fontsize=20,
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


# 25摄氏度  #1
nasa7=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_5.csv')
pre17_1=nasa7.iloc[:,1] * 100

nasa6=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_4.csv')
pre17_2=nasa6.iloc[:,1] * 100

nasa5=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_3.csv')
pre17_3=nasa5.iloc[:,0] * 100

nasa4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_2.csv')
pre17_4=nasa4.iloc[:,2] * 100

nasa3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_1.csv')
pre17_5=nasa3.iloc[:,2] * 100


# 35摄氏度  #2
nasa65=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_10.csv')
pre1_2=nasa65.iloc[:,1] * 100

nasa57=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_2.csv')
pre8_18=nasa57.iloc[:,2] * 100



plot_soh_tail_aligned(label1, pre17_1, threshold=80, pred_skip=68,
                      save_path='D:/desktop/毕业论文图集/RUL/test_25_1.svg')

#图二
plot_soh_tail_aligned(label1, pre17_2, threshold=80, pred_skip=68,
                      save_path='D:/desktop/毕业论文图集/RUL/test_25_2.svg')

# 图一
plot_soh_tail_aligned(label1, pre17_3, threshold=80, pred_skip=30,
                      save_path='D:/desktop/毕业论文图集/RUL/test_25_3.svg')

plot_soh_tail_aligned(label1, pre17_4, threshold=80, pred_skip=68,
                      save_path='D:/desktop/毕业论文图集/RUL/test_25_4.svg')

plot_soh_tail_aligned(label1, pre17_5, threshold=80, pred_skip=68,
                      save_path='D:/desktop/毕业论文图集/RUL/test_25_5.svg')
