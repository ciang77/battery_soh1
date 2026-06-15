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
pre75=nasa75.iloc[:, 0]

nasa76=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa76/b7_b6_16.csv')
pre76=nasa76.iloc[:,0]

nasa65=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa65/b6_b5_23.csv')
pre65=nasa65.iloc[:,1]

nasa67=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa67/b6_b7_13.csv')
pre67=nasa67.iloc[:,1]

nasa57=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa57/b5_b7_10.csv')
pre57=nasa57.iloc[:, 0]

nasa56=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa56/b5_b6_10.csv')
pre56=nasa56.iloc[:, 2]

label5=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/act5.csv', header=None)
label6=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa76/act6.csv', header=None)
label7=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa67/act7.csv', header=None)

label7=label7.iloc[:, 0]
label6=label6.iloc[:, 0]
label5=label5.iloc[:, 0]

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

# 中文字体加载 (注意：这里的size=20决定了图例文字的大小)
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 绘图参数设置
# ==========================================
color_act = '#00429d'
color_pre = '#d62728'
marker_interval = 15
marker_size = 8

# ==========================================
# 3. 绘图执行
# ==========================================
plt.figure(figsize=(8, 6))

# --- 绘制真实值 (改为中文Label) ---
plt.plot(label7,
         color=color_act,
         linestyle='-',
         linewidth=2,
         label='真实值',            # <--- 这里改成中文
         marker='o',
         markevery=marker_interval,
         markersize=marker_size,
         markerfacecolor='white',
         markeredgewidth=1.5,
         zorder=5)

# --- 绘制预测值 (改为中文Label) ---
plt.plot(pre67,
         color=color_pre,
         linestyle='--',
         linewidth=2,
         label='预测值',            # <--- 这里改成中文
         marker='^',
         markevery=marker_interval,
         markersize=marker_size,
         markerfacecolor='white',
         markeredgewidth=1.5,
         zorder=6)

# ==========================================
# 4. 图表美化
# ==========================================
plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

plt.ylabel('SOH', fontsize=20)
plt.xlabel('循环次数', fontproperties=zh_font)

plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

# ==========================================
# ★★★ 关键修改：图例设置 ★★★
# ==========================================
# 使用 prop=zh_font 让图例加载中文字体
# 注意：使用了 prop 后，fontsize参数会失效，字体大小由 zh_font 中的 size=20 决定
plt.legend(loc='lower left',
           prop=zh_font,             # <--- 关键点：指定字体属性为中文字体
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
plt.show()



import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager

# ==========================================
# 1. 全局样式配置 (只需设置一次)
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
# 2. 绘图风格参数 (统一管理)
# ==========================================
style_cfg = {
    'act_color': '#00429d',  # 真实值颜色 (深蓝)
    'pre_color': '#d62728',  # 预测值颜色 (砖红)
    'marker_int': 15,  # 标记间隔
    'marker_size': 8,  # 标记大小
    'line_width': 2,  # 线宽
}


# 定义一个绘图函数，避免重复代码，保持风格绝对统一
def plot_soh_thesis(y_true, y_pred, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- 绘制真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='真实值',
             marker='o',
             markevery=style_cfg['marker_int'],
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
             markevery=style_cfg['marker_int'],
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('循环次数 (次)', fontproperties=zh_font)
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    # --- 图例设置 (中文支持) ---
    plt.legend(loc='lower left',
               prop=zh_font,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

    plt.tight_layout()

    # --- 保存与显示 ---
    if save_path:
        # 确保目录存在（可选，防止报错）
        import os
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()


# ==========================================
# 3. 批量执行绘图 (对应您的 6 组数据)
# ==========================================

# --- 第 1 组: nasa67 ---
# 注意：原代码中这组的保存路径被注释了，这里保持逻辑一致，但如果您想保存，取消注释即可
save_path_1 = 'D:/desktop/nasa67.svg'
# plot_soh_thesis(label7, pre67, save_path=save_path_1) # 如果需要保存请取消注释
plot_soh_thesis(label7, pre67, save_path='D:/desktop/毕业论文图集/nasa/nasa67.svg')  # 暂时不保存，仅展示

# --- 第 2 组: nasa57 ---
plot_soh_thesis(label7, pre57, save_path='D:/desktop/毕业论文图集/nasa/nasa57.svg')

# --- 第 3 组: nasa56 ---
plot_soh_thesis(label6, pre56, save_path='D:/desktop/毕业论文图集/nasa/nasa56.svg')

# --- 第 4 组: nasa76 ---
plot_soh_thesis(label6, pre76, save_path='D:/desktop/毕业论文图集/nasa/nasa76.svg')

# --- 第 5 组: nasa75 ---
plot_soh_thesis(label5, pre75, save_path='D:/desktop/毕业论文图集/nasa/nasa75.svg')

# --- 第 6 组: nasa65 ---
plot_soh_thesis(label5, pre65, save_path='D:/desktop/毕业论文图集/nasa/nasa65.svg')


# plt.figure(figsize=(8, 6))
# plt.plot(label7, '#EE6F68', label='Actual', linewidth=2)
# plt.plot(pre57, '#90CCC4', label='DA-GGN', linewidth=2)
# plt.ylabel('SOH', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/NASA/nasa57.svg', dpi=300, bbox_inches='tight')
# plt.show()
#
#
#
# plt.figure(figsize=(8, 6))
# plt.plot(label6, '#EE6F68', label='Actual', linewidth=2)
# plt.plot(pre56, '#90CCC4', label='DA-GGN', linewidth=2)
# plt.ylabel('SOH', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/NASA/nasa56.svg', dpi=300, bbox_inches='tight')
# plt.show()
#
# plt.figure(figsize=(8, 6))
# plt.plot(label6, '#EE6F68', label='Actual', linewidth=2)
# plt.plot(pre76, '#90CCC4', label='DA-GGN', linewidth=2)
# plt.ylabel('SOH', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/NASA/nasa76.svg', dpi=300, bbox_inches='tight')
# plt.show()
#
# plt.figure(figsize=(8, 6))
# plt.plot(label5, '#EE6F68', label='Actual', linewidth=2)
# plt.plot(pre75, '#90CCC4', label='DA-GGN', linewidth=2)
# plt.ylabel('SOH', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/NASA/nasa75.svg', dpi=300, bbox_inches='tight')
# plt.show()
#
# plt.figure(figsize=(8, 6))
# plt.plot(label5, '#EE6F68', label='Actual', linewidth=2)
# plt.plot(pre65, '#90CCC4', label='DA-GGN', linewidth=2)
# plt.ylabel('SOH', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/NASA/nasa65.svg', dpi=300, bbox_inches='tight')
# plt.show()