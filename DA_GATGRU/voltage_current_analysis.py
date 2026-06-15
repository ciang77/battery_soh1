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

cy8=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#8.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')
cy28=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#28.csv')

cy8 = cy8[(cy8['cycle number'] != 220) ]
cy18 = cy18[(cy18['cycle number'] != 202) ]
cy28 = cy28[(cy28['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
tj8=cy8.iloc[:, selected_columns]
tj18=cy18.iloc[:, selected_columns]
tj28=cy28.iloc[:, selected_columns]
tj18.iloc[:, 1] = tj18.iloc[:, 1] / 1000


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


fig, ax1 = plt.subplots(figsize=(8, 6))



# 绘制电压数据在左侧纵轴
ax1.plot(voltage77, 'r', label='Voltage', linewidth=1.5)
ax1.set_xlabel('Sampling Point', fontsize=30)
ax1.set_ylabel('Voltage', fontsize=30, color='k')
ax1.tick_params(axis='y', labelsize=30, colors='k')
ax1.tick_params(axis='x', labelsize=30)

# 设置电压数据的刻度，使其更加密集
ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax1.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))  # 次刻度


# 绘制电流数据在右侧纵轴
ax2 = ax1.twinx()
ax2.plot(current77, 'b', label='Current', linewidth=1.5)
ax2.set_ylabel('Current', fontsize=30, color='k')
ax2.tick_params(axis='y', labelsize=30, colors='k')
ax2.tick_params(axis='x', labelsize=30)

# 设置电流数据的刻度，使其更加密集
ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax2.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))  # 次刻度
#ax2.set_ylim(top=current77.max() + 0.3)

ax1.set_ylim(top=voltage77.max() * 1.1)
ax2.set_ylim(top=current77.max() * 1.4)
plt.tight_layout()


ax1.legend(loc='lower left', fontsize=25, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0, 0))

# 设置第二个图例的位置在第一个图例上方
ax2.legend(loc='lower left', fontsize=25, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0, 0.15))  # 调整 y 坐标使其在第一个图例上方


#plt.savefig('D:/desktop/DA_GATGRU/NCA_current_voltage.svg', dpi=300, bbox_inches='tight')

plt.show()




'''
nasa7ch=pd.read_csv('D:/desktop/DA_GATGRU/nasa7charge.csv')
nasa7dis=pd.read_csv('D:/desktop/DA_GATGRU/nasa7dis.csv')

cycle1ch = nasa7ch[nasa7ch['cycle'] ==1]
cycle1dis = nasa7dis[nasa7dis['cycle'] ==1]

vch=cycle1ch.iloc[:, 1]
vdis=cycle1dis.iloc[:, 1]

cch=cycle1ch.iloc[:, 2]
cdis=cycle1dis.iloc[:, 2]

result1 = pd.concat([vch, vdis], ignore_index=True)
result2 = pd.concat([cch, cdis], ignore_index=True)

fig, ax1 = plt.subplots(figsize=(8, 6))

# 绘制电压数据在左侧纵轴
ax1.plot(result1, 'r',label='Voltage', linewidth=1.5)
ax1.set_xlabel('Sampling Point', fontsize=30)
ax1.set_ylabel('Voltage', fontsize=30, color='k')
ax1.tick_params(axis='y', labelsize=30, colors='k')
ax1.tick_params(axis='x', labelsize=30)

# 设置电压数据的刻度，使其更加密集
ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax1.yaxis.set_minor_locator(plt.MaxNLocator(nbins=14))  # 次刻度

# 绘制电流数据在右侧纵轴
ax2 = ax1.twinx()
ax2.plot(result2, 'b',label='Current', linewidth=1.5)
ax2.set_ylabel('Current', fontsize=30, color='k')
ax2.tick_params(axis='y', labelsize=30, colors='k')
ax2.tick_params(axis='x', labelsize=30)

# 设置电流数据的刻度，使其更加密集
ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax2.yaxis.set_minor_locator(plt.MaxNLocator(nbins=14))  #

ax1.set_ylim(top=result1.max() * 1.2)
ax2.set_ylim(top=result2.max() * 1.3)
plt.tight_layout()

ax1.legend(loc='lower center', fontsize=25, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0.5, 0))

# 设置第二个图例的位置在第一个图例上方
ax2.legend(loc='lower center', fontsize=25, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0.5, 0.15))  # 调整 y 坐标使其在第一个图例上方

plt.savefig('D:/desktop/DA_GATGRU/NASA_current_voltage.svg', dpi=300, bbox_inches='tight')
plt.show()

'''