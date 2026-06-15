
import torch_geometric

from itertools import chain

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import pandas as pd
from torch_geometric.data import Data

from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import os
import time
from models_new import AGATBD
import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, GATv2Conv
from args import AGATBD_args_parser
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


args = AGATBD_args_parser()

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

import seaborn as sns
import matplotlib.pyplot as plt

# dyj 数据列表
dyj_list = [dyj1, dyj17, dyj35_1, dyj35_2, dyj8, dyj18]
labels = ['CY25_1', 'CY25_17', 'CY35_1', 'CY35_2', 'CY45_8', 'CY45_18']
custom_colors = ['#6DBD44','#64C9D4', '#EE2928', '#A55BA4', '#FFA500', '#008080']

plt.figure(figsize=(8, 6))  # 增宽图像
plt.rcParams['font.family'] = 'Times New Roman'

# 绘制 KDE
for dyj, label, color in zip(dyj_list, labels, custom_colors):
    sns.kdeplot(dyj, label=label, fill=True, alpha=0.4, linewidth=2, color=color, common_norm=False)

# 坐标轴和字体设置
plt.xlabel('Feature Value', fontsize=20)
plt.ylabel('Density', fontsize=20)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

# 添加网格，更清晰
plt.grid(True, linestyle='--', alpha=0.3)

# 图例设置
plt.legend(loc='upper right', fontsize=14, framealpha=0.5)

plt.tight_layout()
plt.savefig('D:/desktop/midu_nca_dyj.svg', dpi=300, bbox_inches='tight')
plt.show()

