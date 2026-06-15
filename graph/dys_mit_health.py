import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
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

df34 = pd.read_csv('D:/desktop/ch34.csv')
df42 = pd.read_csv('D:/desktop/ch42.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1284)]

result34 = df34.groupby('Cycle_Index').last().reset_index()
result42 = df42.groupby('Cycle_Index').last().reset_index()


capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)

capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)


#soh34.to_csv('D:/desktop/mitsoh34.csv', index=False)
#soh42.to_csv('D:/desktop/mitsoh42.csv', index=False)

'''
plt.plot(capacity34, label='ch34', color='g')
plt.plot(capacity42, label='ch4', color='r')
plt.ylabel('time', fontsize = 134)
plt.xlabel('cycle', fontsize = 134)
plt.legend(loc='upper right')
plt.show()

plt.plot(soh34, label='ch34', color='g')
plt.plot(soh42, label='ch4', color='r')
plt.ylabel('time', fontsize = 134)
plt.xlabel('cycle', fontsize = 134)
plt.legend(loc='upper right')
plt.show()
'''
# 等压降时间
discharge42 = df42[(df42['Discharge_Capacity'] >= 0.0001)]
discharge34 = df34[(df34['Discharge_Capacity'] >= 0.0001)]

v34 = discharge34[(discharge34['Voltage'] > 2.3999) & (discharge34['Voltage'] < 3.520)]
v42 = discharge42[(discharge42['Voltage'] > 2.3999) & (discharge42['Voltage'] < 3.520)]

first_v34 = v34.groupby('Cycle_Index').first().reset_index()
first_vt34 = first_v34.iloc[:, 2]
first_v42 = v42.groupby('Cycle_Index').first().reset_index()
first_vt42 = first_v42.iloc[:, 2]

last_v34 = v34.groupby('Cycle_Index').last().reset_index()
last_vt34 = last_v34.iloc[:, 2]
last_v42 = v42.groupby('Cycle_Index').last().reset_index()
last_vt42 = last_v42.iloc[:, 2]

dyj34 = last_vt34 - first_vt34
dyj42 = last_vt42 - first_vt42

ldyj42 = sm.nonparametric.lowess(dyj42.values, dyj42.index.values, frac=0.2)
sdyj42= pd.DataFrame(ldyj42, index=dyj42.index, columns=['Index', 'Smoothed'])
dyj42=sdyj42.iloc[:, 1]

ldyj34 = sm.nonparametric.lowess(dyj34.values, dyj34.index.values, frac=0.2)
sdyj34 = pd.DataFrame(ldyj34, index=dyj34.index, columns=['Index', 'Smoothed'])
dyj34=sdyj34.iloc[:, 1]
'''
plt.plot(dyj34, label='ch5', color='g')
plt.plot(dyj42, label='ch4', color='r')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()

pearson_corr34 = dyj34.corr(soh34)
print("等压降时间：", pearson_corr34)
pearson_corr42 = dyj42.corr(soh42)
print("等压降时间：", pearson_corr42)
'''

# 等压升时间
charge34 = df34[(df34['Charge_Capacity']<= 1.03401)]
charge42 = df42[(df42['Charge_Capacity']<= 1.03401)]

cycle777 = charge34[charge34['Cycle_Index'] == 167]

plt.rcParams['font.family'] = 'Times New Roman'
plt.figure(figsize=(8, 6))

x =cycle777.iloc[:, 7]
y =cycle777.iloc[:, 1]
y = y - y.min()

plt.plot(y, x,color= '#64C9D4')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Time', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/health_metrics3.svg', dpi=300, bbox_inches='tight')
plt.show()