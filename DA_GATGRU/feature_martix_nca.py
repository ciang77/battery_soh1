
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

cy15=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')
cy16=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#8.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#4.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]

result15 = xj15.groupby('cycle number').last().reset_index()
#result15= result15[(result15['Q discharge/mA.h'] > 1000)]

capacity15 = result15.iloc[:, 3]
first_element15 = capacity15.iloc[0]
soh15 = (capacity15 / first_element15)

result16 = xj16.groupby('cycle number').last().reset_index()
#result16= result16[(result16['Q discharge/mA.h'] > 1000)]
capacity16 = result16.iloc[:, 3]
first_element16 = capacity16.iloc[0]
soh16 = (capacity16 / first_element16)

result18 = xj18.groupby('cycle number').last().reset_index()
capacity18 = result18.iloc[:, 3]
first_element18 = capacity18.iloc[0]
soh18 = (capacity18 / first_element18)


import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from scipy.interpolate import CubicSpline


def replace_values_below_threshold(series, threshold=0.4):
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
soh15 = replace_values_below_threshold(soh15)
soh16 = replace_values_below_threshold(soh16)



selected_columns1 = [0,2,4,8]
tj15=cy15.iloc[:, selected_columns1]
tj16=cy16.iloc[:, selected_columns1]
tj18=cy18.iloc[:, selected_columns1]

v15 = tj15[(tj15['Ecell/V'] > 3.3999) & (tj15['Ecell/V'] < 3.720)& (tj15['Q discharge/mA.h'] < 10)]
v16 = tj16[(tj16['Ecell/V'] > 3.3999) & (tj16['Ecell/V'] < 3.720)& (tj16['Q discharge/mA.h'] < 10)]
v18 = tj18[(tj18['Ecell/V'] > 3.6) & (tj18['Ecell/V'] < 3.85)& (tj18['Q discharge/mA.h'] < 10)]

fv15 = v15.groupby('cycle number').first().reset_index()
fvt15 = fv15.iloc[:, 1]
fv16 = v16.groupby('cycle number').first().reset_index()
fvt16 = fv16.iloc[:, 1]
fv18= v18.groupby('cycle number').first().reset_index()
fvt18 = fv18.iloc[:, 1]

last_v15 = v15.groupby('cycle number').last().reset_index()
last_vt15 = last_v15.iloc[:, 1]
last_v16 = v16.groupby('cycle number').last().reset_index()
last_vt16 = last_v16.iloc[:, 1]
last_v18 = v18.groupby('cycle number').last().reset_index()
last_vt18 = last_v18.iloc[:, 1]

dyj15=last_vt15-fvt15
dyj16=last_vt16-fvt16
dyj18=last_vt18-fvt18

pearson12 = dyj18.corr(soh18)
print("dengyajiang时间：", pearson12)

# 恒流充电时间
selected_columns2 = [0,3,4,5,8]
cc18=cy18.iloc[:, selected_columns2]
c18 = cc18[(cc18['<I>/mA'] > 1700) ]

ccf18 = c18.groupby('cycle number').first().reset_index()
ccl18=c18.groupby('cycle number').last().reset_index()

ccft18 = ccf18.iloc[:, 1]
cclt18 = ccl18.iloc[:, 1]

cct18=cclt18-ccft18

pearson128 = cct18.corr(soh18)
print("恒流充电时间：", pearson128)



# 恒压充电时间
cv18 = cc18[(cc18['<I>/mA'] < 1700)& (cc18['<I>/mA'] >0)]

cvf18 = c18.groupby('cycle number').first().reset_index()
cvl18=cv18.groupby('cycle number').last().reset_index()

cvft18 = cvf18.iloc[:, 1]
cvlt18 = cvl18.iloc[:, 1]

cvt18=cvlt18-cvft18

pearson1= cvt18.corr(soh18)
print("恒压充电时间：", pearson1)


# 放电初始电压
dis_v18=tj18[(tj18['Q discharge/mA.h'] >0)]
dis_v18 = dis_v18.groupby('cycle number').first().reset_index()
dis_18=dis_v18.iloc[:, 2]

pearson2= dis_18.corr(soh18)
print("放电初始电压：", pearson2)

# 截止电压
zhuan18=tj18[(tj18['Q discharge/mA.h'] >0)]
zhuan_v18 = zhuan18.groupby('cycle number').last().reset_index()
zhuan_18=zhuan_v18.iloc[:, 2]

pearson3= zhuan_18.corr(soh18)
print("截止电压：", pearson3)


data = pd.DataFrame({
    'SOH': soh18,
    'H6': dyj18,
    'H7': zhuan_18,
    'H8': dis_18,
    'H9': cvt18,
    'H10': cct18
})
# 计算 Pearson 相关系数矩阵
corr_matrix = data.corr()
import seaborn as sns
# 绘制热力图
print(corr_matrix)

plt.figure(figsize=(8, 6))
ax = sns.heatmap(corr_matrix, annot=True, fmt=".4f", cmap='coolwarm', cbar=True,square=True)

# 设置坐标轴字体大小
ax.tick_params(axis='x', labelsize=16)  # 设置 x 轴刻度字体大小
ax.tick_params(axis='y', labelsize=16)  # 设置 y 轴刻度字体大小
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=16)
plt.savefig('D:/desktop/DA_GATGRU/NCA_MARTIX.svg', dpi=300, bbox_inches='tight')
plt.show()