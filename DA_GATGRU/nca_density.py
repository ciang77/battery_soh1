import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt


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
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#1.csv')
cy17=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#17.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]
xj17=cy17.iloc[:, selected_columns]


selected_columns1 = [0,2,4,8]
tj15=cy15.iloc[:, selected_columns1]
tj16=cy16.iloc[:, selected_columns1]
tj18=cy18.iloc[:, selected_columns1]
tj17=cy17.iloc[:, selected_columns1]

v15 = tj15[(tj15['Ecell/V'] > 3.3999) & (tj15['Ecell/V'] < 3.720)& (tj15['Q discharge/mA.h'] < 10)]
v16 = tj16[(tj16['Ecell/V'] > 3.3999) & (tj16['Ecell/V'] < 3.720)& (tj16['Q discharge/mA.h'] < 10)]
v18 = tj18[(tj18['Ecell/V'] > 3.6) & (tj18['Ecell/V'] < 3.85)& (tj18['Q discharge/mA.h'] < 10)]
v17 = tj17[(tj17['Ecell/V'] > 3.3999) & (tj17['Ecell/V'] < 3.720)& (tj17['Q discharge/mA.h'] < 10)]

fv15 = v15.groupby('cycle number').first().reset_index()
fvt15 = fv15.iloc[:, 1]
fv16 = v16.groupby('cycle number').first().reset_index()
fvt16 = fv16.iloc[:, 1]
fv17= v17.groupby('cycle number').first().reset_index()
fvt17 = fv17.iloc[:, 1]
fv18= v18.groupby('cycle number').first().reset_index()
fvt18 = fv18.iloc[:, 1]

last_v15 = v15.groupby('cycle number').last().reset_index()
last_vt15 = last_v15.iloc[:, 1]
last_v16 = v16.groupby('cycle number').last().reset_index()
last_vt16 = last_v16.iloc[:, 1]
last_v17 = v17.groupby('cycle number').last().reset_index()
last_vt17 = last_v17.iloc[:, 1]
last_v18 = v18.groupby('cycle number').last().reset_index()
last_vt18 = last_v18.iloc[:, 1]

dyj15=last_vt15-fvt15
dyj16=last_vt16-fvt16
dyj17=last_vt17-fvt17
dyj18=last_vt18-fvt18


plt.figure(figsize=(8, 6))
plt.rcParams['font.family'] = 'Times New Roman'
custom_colors = ['#6DBD44','#64C9D4', '#EE2928', '#A55BA4']


sns.kdeplot(dyj18, label='NCA-25-1', fill=True, color=custom_colors[2])
sns.kdeplot(dyj16, label='NCA-45-8', fill=True, color=custom_colors[1])
sns.kdeplot(dyj15, label='NCA-45-18', fill=True, color=custom_colors[0])

sns.kdeplot(dyj17, label='NCA-25-17', fill=True, color=custom_colors[3])

plt.xlabel('Feature Value',fontsize = 20)
plt.ylabel('Density',fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/nca_dyj.svg', dpi=300, bbox_inches='tight')
plt.show()