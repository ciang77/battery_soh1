import pandas as pd
from torch_geometric.data import Data
from funs import predicting, get_model_list
import pyperclip
import torch
from torch import nn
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
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.patches import ConnectionPatch
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, GATv2Conv
from args import AGATBD_args_parser
from torch_geometric.nn import global_mean_pool
import argparse
import pandas as pd
import numpy as np
import torch
import dgl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt
import dgl.nn as dglnn
import dgl.function as fn
from sklearn.preprocessing import MinMaxScaler
import dgl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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
cy28=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#28.csv')

cy8 = cy8[(cy8['cycle number'] != 220)& (cy8['Q discharge/mA.h'] >0) ]
cy18 = cy18[(cy18['cycle number'] != 202) & (cy18['Q discharge/mA.h'] >0)]
cy28 = cy28[(cy28['cycle number'] != 202) & (cy28['Q discharge/mA.h'] >0)]

selected_columns = [2,3,4,5,8]
tj8=cy8.iloc[:, selected_columns]
tj18=cy18.iloc[:, selected_columns]
tj28=cy28.iloc[:, selected_columns]
tj18.iloc[:, 1] = tj18.iloc[:, 1] / 1000




# 电压电流分析

cycle77 = tj18[tj18['cycle number'] ==67]
cycle77 = cycle77.reset_index(drop=True)
current77 = cycle77.iloc[:, 1]
voltage77 = cycle77.iloc[:, 0]

cycle177 = tj18[tj18['cycle number'] ==177]
cycle177 = cycle177.reset_index(drop=True)
current177 = cycle177.iloc[:, 1]
voltage177 = cycle177.iloc[:, 0]

cycle277 = tj18[tj18['cycle number'] ==277]
cycle277 = cycle277.reset_index(drop=True)
current277 = cycle277.iloc[:, 1]
voltage277 = cycle277.iloc[:, 0]

cycle377 = tj18[tj18['cycle number'] ==377]
cycle377 = cycle377.reset_index(drop=True)
current377 = cycle377.iloc[:, 1]
voltage377 = cycle377.iloc[:, 0]

plt.figure(figsize=(8, 6))

plt.rcParams['font.family'] = 'Times New Roman'

plt.plot(current77, '#6DBD44',label='cycle 77')
plt.plot(current177,'#64C9D4', label='cycle 177')
plt.plot(current277, '#EE2928',label='cycle 277')
plt.plot(current377, '#A55BA4',label='cycle 377')
plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower center',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
ax_inset = inset_axes(plt.gca(), width="30%", height="30%", loc='upper center')  # 调整位置和大小
ax_inset.plot(current77, '#6DBD44', label='cycle 77')
ax_inset.plot(current177, '#64C9D4', label='cycle 177')
ax_inset.plot(current277, '#EE2928', label='cycle 277')
ax_inset.plot(current377, '#A55BA4', label='cycle 377')

# 放大子图中指定位置
ax_inset.set_xlim([250, 300])  # 设置x轴放大范围
ax_inset.set_ylim([-3, -2])  # 设置y轴放大范围
ax_inset.set_xticks([])  # 隐藏x轴刻度
ax_inset.set_yticks([])  # 隐藏y轴刻度
plt.savefig('D:/desktop/DA_GATGRU/discurrent_cycle.svg', dpi=300, bbox_inches='tight')
plt.show()



plt.figure(figsize=(8, 6))
plt.plot(voltage77, '#6DBD44',label='cycle 77')
plt.plot(voltage177,'#64C9D4', label='cycle 177')
plt.plot(voltage277, '#EE2928',label='cycle 277')
plt.plot(voltage377, '#A55BA4',label='cycle 377')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()

ax_inset = inset_axes(plt.gca(), width="30%", height="30%", loc='upper center')  # 调整位置和大小
ax_inset.plot(voltage77, '#6DBD44', label='cycle 77')
ax_inset.plot(voltage177, '#64C9D4', label='cycle 177')
ax_inset.plot(voltage277, '#EE2928', label='cycle 277')
ax_inset.plot(voltage377, '#A55BA4', label='cycle 377')

# 放大子图中指定位置
ax_inset.set_xlim([125,130])  # 设置x轴放大范围
ax_inset.set_ylim([3.4, 3.5])  # 设置y轴放大范围
ax_inset.set_xticks([])  # 隐藏x轴刻度
ax_inset.set_yticks([])  # 隐藏y轴刻度
plt.savefig('D:/desktop/DA_GATGRU/disvoltage_cycle.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.rcParams['font.family'] = 'Times New Roman'



