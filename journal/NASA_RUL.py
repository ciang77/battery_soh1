import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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



nasa75=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/b7_b5_41.csv')
pre75=nasa75.iloc[:, 0] * 100

nasa76=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa76/b7_b6_16.csv')
pre76=nasa76.iloc[:,0] * 100

nasa65=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa65/b6_b5_23.csv')
pre65=nasa65.iloc[:,1] * 100

nasa67=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa67/b6_b7_13.csv')
pre67=nasa67.iloc[:,1] * 100

nasa57=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa57/b5_b7_10.csv')
pre57=nasa57.iloc[:, 0] * 100

nasa56=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa56/b5_b6_10.csv')
pre56=nasa56.iloc[:, 2] * 100

label5=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/act5.csv', header=None)
label6=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa76/act6.csv', header=None)
label7=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa67/act7.csv', header=None)

label7=label7.iloc[:, 0] * 100
label6=label6.iloc[:, 0] * 100
label5=label5.iloc[:, 0] * 100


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


plot_soh_tail_aligned(label7, pre67, threshold=80, pred_skip=50,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA7_30.svg')

#图二
plot_soh_tail_aligned(label7, pre57, threshold=80, pred_skip=84,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA7_50.svg')



plot_soh_tail_aligned(label6, pre56, threshold=80, pred_skip=50,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA6_30.svg')

#图二
plot_soh_tail_aligned(label6, pre76, threshold=80, pred_skip=84,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA6_50.svg')


plot_soh_tail_aligned(label5, pre65, threshold=80, pred_skip=50,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA5_30.svg')

#图二
plot_soh_tail_aligned(label5, pre75, threshold=80, pred_skip=84,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA5_50.svg')