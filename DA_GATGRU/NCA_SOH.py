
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

cy8=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#8.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')
cy251=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#1.csv')
cy17=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#17.csv')
cy351=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY35-05_1-#1.csv')
cy2=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY35-05_1-#2.csv')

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
capacity18=capacity18/1000
capacity251=capacity251/1000
capacity17=capacity17/1000
capacity351=capacity351/1000
capacity2=capacity2/1000

plt.figure(figsize=(8, 6))
plt.plot(capacity251, '#EE2928', linewidth=2)
plt.plot(capacity17, '#EE2928', label='NCA-CY-25-0.5/1', linewidth=2)
plt.plot(capacity351, '#64C9D4', linewidth=2)
plt.plot(capacity2, '#64C9D4', label='NCA-CY-35-0.5/1', linewidth=2)
plt.plot(capacity8, '#6DBD44', linewidth=2)
plt.plot(capacity18, '#6DBD44', label='NCA-CY-45-0.5/1', linewidth=2)

plt.ylabel('Capacity', fontsize=20)
plt.xlabel('Cycle ', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/nca_capccity.svg', dpi=300, bbox_inches='tight')
plt.show()

