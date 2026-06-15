
import torch_geometric

from itertools import chain

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import pandas as pd
from torch_geometric.data import Data

from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import os
import time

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
cy1=pd.read_csv('D:/desktop/NCA/CY25-05_1-#1.csv')
cy17=pd.read_csv('D:/desktop/NCA/CY25-05_1-#17.csv')
cy35_1=pd.read_csv('D:/desktop/NCA/CY35-05_1-#1.csv')
cy35_2=pd.read_csv('D:/desktop/NCA/CY35-05_1-#2.csv')
cy8=pd.read_csv('D:/desktop/NCA/CY45-05_1-#8.csv')
cy18=pd.read_csv('D:/desktop/NCA/CY45-05_1-#18.csv')



selected_columns = [2,3,4,5,8]
xj1=cy1.iloc[:, selected_columns]
xj17=cy17.iloc[:, selected_columns]
xj35_1=cy35_1.iloc[:, selected_columns]
xj35_2=cy35_2.iloc[:, selected_columns]
xj8=cy8.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]


selected_columns1 = [0,2,4,8]
tj1=cy1.iloc[:, selected_columns1]
tj17=cy17.iloc[:, selected_columns1]
tj35_1=cy35_1.iloc[:, selected_columns1]
tj35_2=cy35_2.iloc[:, selected_columns1]
tj8=cy8.iloc[:, selected_columns1]
tj18=cy18.iloc[:, selected_columns1]

v1 = tj1[(tj1['Ecell/V'] > 3.3999) & (tj1['Ecell/V'] < 3.720)& (tj1['Q discharge/mA.h'] < 10)]
v17 = tj17[(tj17['Ecell/V'] > 3.3999) & (tj17['Ecell/V'] < 3.720)& (tj17['Q discharge/mA.h'] < 10)]
v18 = tj18[(tj18['Ecell/V'] > 3.3999) & (tj18['Ecell/V'] < 3.720)& (tj18['Q discharge/mA.h'] < 10)]

v35_1 = tj35_1[(tj35_1['Ecell/V'] > 3.3999) & (tj35_1['Ecell/V'] < 3.720) & (tj35_1['Q discharge/mA.h'] < 10)]
v35_2 = tj35_2[(tj35_2['Ecell/V'] > 3.3999) & (tj35_2['Ecell/V'] < 3.720) & (tj35_2['Q discharge/mA.h'] < 10)]
v8= tj8[(tj8['Ecell/V'] > 3.3999) & (tj8['Ecell/V'] < 3.720) & (tj8['Q discharge/mA.h'] < 10)]


fv1 = v1.groupby('cycle number').first().reset_index()
fvt1 = fv1.iloc[:, 1]
fv17 = v17.groupby('cycle number').first().reset_index()
fvt17 = fv17.iloc[:, 1]
fv18= v18.groupby('cycle number').first().reset_index()
fvt18 = fv18.iloc[:, 1]

last_v1 = v1.groupby('cycle number').last().reset_index()
last_vt1 = last_v1.iloc[:, 1]
last_v17 = v17.groupby('cycle number').last().reset_index()
last_vt17 = last_v17.iloc[:, 1]
last_v18 = v18.groupby('cycle number').last().reset_index()
last_vt18 = last_v18.iloc[:, 1]


# 处理 v35_1
fv35_1 = v35_1.groupby('cycle number').first().reset_index()
fvt35_1 = fv35_1.iloc[:, 1]
last_v35_1 = v35_1.groupby('cycle number').last().reset_index()
last_vt35_1 = last_v35_1.iloc[:, 1]


# 处理 v35_2
fv35_2 = v35_2.groupby('cycle number').first().reset_index()
fvt35_2 = fv35_2.iloc[:, 1]
last_v35_2 = v35_2.groupby('cycle number').last().reset_index()
last_vt35_2 = last_v35_2.iloc[:, 1]


# 处理 v8
fv8 = v8.groupby('cycle number').first().reset_index()
fvt8 = fv8.iloc[:, 1]
last_v8 = v8.groupby('cycle number').last().reset_index()
last_vt8 = last_v8.iloc[:, 1]

dyj35_1 = last_vt35_1 - fvt35_1
dyj1=last_vt1-fvt1
dyj17=last_vt17-fvt17
dyj18=last_vt18-fvt18
dyj8 = last_vt8 - fvt8
dyj35_2 = last_vt35_2 - fvt35_2


import seaborn as sns
import matplotlib.pyplot as plt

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

# 温度分组配色（同色系不同深浅）
custom_colors = [
    '#2F5597', '#6D9EEB',      # 25℃
    '#C55A11', '#F4B183',      # 35℃
    '#2E8B57', '#66CDAA'       # 45℃
]

# ==========================================
# 2. KDE函数（等价 seaborn）
# ==========================================
def plot_kde(ax, data, label, color,
             bw_method='scott',
             cut=3,
             gridsize=1000,
             fill_alpha=0.25):

    data = np.asarray(data)
    kde = gaussian_kde(data, bw_method=bw_method)

    bandwidth = np.sqrt(kde.covariance)[0][0]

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


# ==========================================
# 3. 数据
# ==========================================
dyj_list = [dyj1, dyj17, dyj35_1, dyj35_2, dyj8, dyj18]
labels = ['CY25_1', 'CY25_17', 'CY35_1', 'CY35_2', 'CY45_8', 'CY45_18']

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

# 统一横轴范围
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

ax.legend(loc='upper left',
          fontsize=14,
          frameon=True,
          facecolor='white',
          edgecolor='black',
          ncol=2)   # 6条曲线分两列更紧凑

plt.tight_layout()

plt.savefig('D:/desktop/midu_nca_dyj.svg',
            dpi=600,
            bbox_inches='tight')

plt.show()
