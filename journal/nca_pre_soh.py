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



nasa75=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_13.csv')
pre1_17=nasa75.iloc[:, 2] * 100

nasa76=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_5.csv')
pre17_1=nasa76.iloc[:,0] * 100

nasa65=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_10.csv')
pre1_2=nasa65.iloc[:,1] * 100

nasa67=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_12.csv')
pre2_1=nasa67.iloc[:,1] * 100

nasa57=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_2.csv')
pre8_18=nasa57.iloc[:,2] * 100

nasa56=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/tj18_tj8_2.csv')
pre18_8=nasa56.iloc[:, 0] * 100

label17=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/act17.csv', header=None)
label1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/act1.csv', header=None)
label2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/act2.csv', header=None)
label351=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/act1.csv', header=None)
label18=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/act18.csv', header=None)
label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/act8.csv', header=None)

label17 = label17.iloc[:, 0] * 100
label1  = label1.iloc[:, 0] * 100
label2  = label2.iloc[:, 0] * 100
label351 = label351.iloc[:, 0] * 100
label18 = label18.iloc[:, 0] * 100
label8  = label8.iloc[:, 0] * 100

x17 = np.arange(len(pre1_17))
x1 = np.arange(len(pre17_1))
x2 = np.arange(len(pre1_2))
x351 = np.arange(len(pre2_1))
x18 = np.arange(len(pre8_18))
x8 = np.arange(len(pre18_8))

error17 = np.abs(pre1_17 - label17)
error1 = np.abs(pre17_1 - label1)
error2 = np.abs(pre1_2 - label2)
error351 = np.abs(pre2_1 - label351)
error18 = np.abs(pre8_18 - label18)
error8 = np.abs(pre18_8 - label8)

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager

# ==========================================
# 1. 全局样式配置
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

zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 绘图风格参数
# ==========================================
style_cfg = {
    'act_color': '#00429d',
    'pre_color': '#d62728',
    'marker_size': 8,
    'line_width': 2,
    # 'marker_int': 15  <-- 这个固定参数删除了，改为在函数内动态计算
}


# ==========================================
# 3. 核心绘图函数 (引入动态间隔算法)
# ==========================================
def plot_soh_thesis(y_true, y_pred, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- ★★★ 核心修改：动态计算标记间隔 ★★★ ---
    # 逻辑：无论数据总长度是多少，我们希望整张图上只显示约 12 个标记
    # 这样，数据少时间隔小，数据多时间隔自动变大
    total_len = len(y_true)
    target_markers = 12  # 你希望线上有多少个符号（建议 10-15 个）
    dynamic_interval = max(1, total_len // target_markers)
    # -----------------------------------------------

    # --- 绘制真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='Actual',
             marker='o',
             markevery=dynamic_interval,  # 使用动态计算的间隔
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 绘制预测值 ---
    plt.plot(y_pred,
             color=style_cfg['pre_color'],
             linestyle='--',
             linewidth=style_cfg['line_width'],
             label='Prediction',
             marker='^',
             markevery=dynamic_interval,  # 使用动态计算的间隔
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    # --- 图例设置 ---
    plt.legend(loc='lower left',
               fontsize=20,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

    plt.tight_layout()

    # --- 保存与显示 ---
    if save_path:
        import os
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()


# ==========================================
# 4. 批量执行绘图
# ==========================================

# --- 第 1 组: 1_17 ---
plot_soh_thesis(label17, pre1_17, save_path='D:/desktop/毕业论文图集/NCA/1_17.svg')

# --- 第 2 组: 17_1 ---
plot_soh_thesis(label1, pre17_1, save_path='D:/desktop/毕业论文图集/NCA/17_1.svg')

# --- 第 3 组: 1_2 ---
plot_soh_thesis(label2, pre1_2, save_path='D:/desktop/毕业论文图集/NCA/1_2.svg')

# --- 第 4 组: 2_1 ---
plot_soh_thesis(label351, pre2_1, save_path='D:/desktop/毕业论文图集/NCA/2_1.svg')

# --- 第 5 组: 8_18 ---
plot_soh_thesis(label18, pre8_18, save_path='D:/desktop/毕业论文图集/NCA/8_18.svg')

# --- 第 6 组: 18_8 ---
plot_soh_thesis(label8, pre18_8, save_path='D:/desktop/毕业论文图集/NCA/18_8.svg')
