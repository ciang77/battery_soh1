import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import torch_geometric
from args import AGATBD_args_parser
import os
from itertools import chain
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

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

cy15=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#15.csv')
cy16=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#14.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]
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

cy11=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#11.csv')
cy12=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY25-05_1-#12.csv')
cy1=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY35-05_1-#1.csv')

cy2=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY35-05_1-#2.csv')
cy27=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#27.csv')
cy28=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#28.csv')

v1= cy1[(cy1['Q charge/mA.h'] > 1000)&(cy1['<I>/mA'] < 10)]
v2= cy2[(cy2['Q charge/mA.h'] >1000)&(cy2['<I>/mA'] < 10)]
v11= cy11[(cy11['Q charge/mA.h'] > 1000)&(cy11['<I>/mA'] < 10)]
v12= cy12[(cy12['Q charge/mA.h'] > 1000)&(cy12['<I>/mA'] < 10)]
v28= cy28[(cy28['Q charge/mA.h'] > 1000)&(cy28['<I>/mA'] < 10)]
v27= cy27[(cy27['Q charge/mA.h'] > 1000)&(cy27['<I>/mA'] < 10)]

selected_columns = [2,8]
cy1=v1.iloc[:, selected_columns]
cy2=v2.iloc[:, selected_columns]
cy11=v11.iloc[:, selected_columns]
cy12=v12.iloc[:, selected_columns]
cy27=v27.iloc[:, selected_columns]
cy28=v28.iloc[:, selected_columns]



plt.rc('font', family='Times New Roman')
import matplotlib.cm as cm
unique_cycles = cy28['cycle number'].unique()
colors = cm.viridis(np.linspace(0, 1, len(unique_cycles)))  # 使用 viridis 颜色映射

# 绘制每个循环的数据
plt.figure(figsize=(8, 6))
for i, cycle in enumerate(unique_cycles):
    cycle_data = cy28[cy28['cycle number'] == cycle].reset_index(drop=True)
    cycle_data = cycle_data.iloc[:10]
    plt.plot(cycle_data.index, cycle_data['Ecell/V'], color=colors[i])

plt.xlabel('Sample point', fontsize=20)
plt.ylabel('Voltage', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.title('CY45-05/1#28', fontsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/DA_GATGRU/NCA/CY45_28.svg', dpi=300, bbox_inches='tight')
plt.show()

unique_cycles27 = cy27['cycle number'].unique()
colors = cm.viridis(np.linspace(0, 1, len(unique_cycles27)))  # 使用 viridis 颜色映射

# 绘制每个循环的数据
plt.figure(figsize=(8, 6))
for i, cycle in enumerate(unique_cycles27):
    cycle_data = cy27[cy27['cycle number'] == cycle].reset_index(drop=True)
    cycle_data = cycle_data.iloc[:10]
    plt.plot(cycle_data.index, cycle_data['Ecell/V'], color=colors[i])

plt.xlabel('Sample point', fontsize=20)
plt.ylabel('Voltage', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.title('CY45-05/1#27', fontsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/DA_GATGRU/NCA/CY45_27.svg', dpi=300, bbox_inches='tight')
plt.show()

unique_cycles2 = cy2['cycle number'].unique()
colors = cm.viridis(np.linspace(0, 1, len(unique_cycles2)))  # 使用 viridis 颜色映射

# 绘制每个循环的数据
plt.figure(figsize=(8, 6))
for i, cycle in enumerate(unique_cycles2):
    cycle_data = cy2[cy2['cycle number'] == cycle].reset_index(drop=True)
    cycle_data = cycle_data.iloc[:10]
    plt.plot(cycle_data.index, cycle_data['Ecell/V'], color=colors[i])

plt.xlabel('Sample point', fontsize=20)
plt.ylabel('Voltage', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.title('CY35-05/1#2', fontsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/DA_GATGRU/NCA/CY35_2.svg', dpi=300, bbox_inches='tight')
plt.show()

unique_cycles1 = cy1['cycle number'].unique()
colors = cm.viridis(np.linspace(0, 1, len(unique_cycles1)))  # 使用 viridis 颜色映射

# 绘制每个循环的数据
plt.figure(figsize=(8, 6))
for i, cycle in enumerate(unique_cycles1):
    cycle_data = cy1[cy1['cycle number'] == cycle].reset_index(drop=True)
    cycle_data = cycle_data.iloc[:10]
    plt.plot(cycle_data.index, cycle_data['Ecell/V'], color=colors[i])

plt.xlabel('Sample point', fontsize=20)
plt.ylabel('Voltage', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.title('CY35-05/1#1', fontsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/DA_GATGRU/NCA/CY35_1.svg', dpi=300, bbox_inches='tight')
plt.show()

unique_cycles11 = cy11['cycle number'].unique()
colors = cm.viridis(np.linspace(0, 1, len(unique_cycles11)))  # 使用 viridis 颜色映射

# 绘制每个循环的数据
plt.figure(figsize=(8, 6))
for i, cycle in enumerate(unique_cycles11):
    cycle_data = cy11[cy11['cycle number'] == cycle].reset_index(drop=True)
    cycle_data = cycle_data.iloc[:10]
    plt.plot(cycle_data.index, cycle_data['Ecell/V'], color=colors[i])

plt.xlabel('Sample point', fontsize=20)
plt.ylabel('Voltage', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.title('CY25-05/1#11', fontsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/DA_GATGRU/NCA/CY25_11.svg', dpi=300, bbox_inches='tight')
plt.show()

unique_cycles12 = cy12['cycle number'].unique()
colors = cm.viridis(np.linspace(0, 1, len(unique_cycles12)))  # 使用 viridis 颜色映射

# 绘制每个循环的数据
plt.figure(figsize=(8, 6))
for i, cycle in enumerate(unique_cycles12):
    cycle_data = cy12[cy12['cycle number'] == cycle].reset_index(drop=True)
    cycle_data = cycle_data.iloc[:10]
    plt.plot(cycle_data.index, cycle_data['Ecell/V'], color=colors[i])

plt.xlabel('Sample point', fontsize=20)
plt.ylabel('Voltage', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.title('CY25-05/1#12', fontsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/DA_GATGRU/NCA/CY25_13.svg', dpi=300, bbox_inches='tight')
plt.show()



