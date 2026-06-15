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
df28 = pd.read_csv('D:/desktop/ch28.csv')
df5 = pd.read_csv('D:/desktop/ch5.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1284)]
df28 = df28[(df28['Cycle_Index'] != 0) & (df28['Cycle_Index'] != 1146)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]

result34 = df34.groupby('Cycle_Index').last().reset_index()
result42 = df42.groupby('Cycle_Index').last().reset_index()
result28 = df28.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()


capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)


capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)

capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)

capacity28 = result28.iloc[:, 9]
first_element28 = capacity28.iloc[0]
soh28 = (capacity28 / first_element28)
#soh34.to_csv('D:/desktop/mitsoh34.csv', index=False)
#soh42.to_csv('D:/desktop/mitsoh42.csv', index=False)

'''
plt.plot(capacity5, label='ch34', color='g')
plt.plot(capacity42, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()

plt.plot(soh5, label='ch34', color='g')
plt.plot(soh42, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()
'''
# 等压降时间
discharge5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]
discharge42 = df42[(df42['Discharge_Capacity'] >= 0.0001)]
discharge34 = df34[(df34['Discharge_Capacity'] >= 0.0001)]
discharge28 = df28[(df28['Discharge_Capacity'] >= 0.0001)]
v28 = discharge28[(discharge28['Voltage'] > 2.39999) & (discharge28['Voltage'] < 3.520)]
v34 = discharge34[(discharge34['Voltage'] > 2.3999) & (discharge34['Voltage'] < 3.520)]
v42 = discharge42[(discharge42['Voltage'] > 2.3999) & (discharge42['Voltage'] < 3.520)]
v5 = discharge5[(discharge5['Voltage'] > 2.3999) & (discharge5['Voltage'] < 3.520)]

first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 2]
first_v28 = v28.groupby('Cycle_Index').first().reset_index()
first_vt28 = first_v28.iloc[:, 2]
first_v34 = v34.groupby('Cycle_Index').first().reset_index()
first_vt34 = first_v34.iloc[:, 2]
first_v42 = v42.groupby('Cycle_Index').first().reset_index()
first_vt42 = first_v42.iloc[:, 2]

last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 2]
last_v28 = v28.groupby('Cycle_Index').last().reset_index()
last_vt28 = last_v28.iloc[:, 2]
last_v34 = v34.groupby('Cycle_Index').last().reset_index()
last_vt34 = last_v34.iloc[:, 2]
last_v42 = v42.groupby('Cycle_Index').last().reset_index()
last_vt42 = last_v42.iloc[:, 2]

dyj28 = last_vt28 - first_vt28
dyj34 = last_vt34 - first_vt34
dyj42 = last_vt42 - first_vt42
dyj5 = last_vt5 - first_vt5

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
charge5 = df5[(df5['Charge_Capacity']<= 1.03401)]
charge28 = df28[(df28['Charge_Capacity']<= 1.03401)]
charge34 = df34[(df34['Charge_Capacity']<= 1.03401)]
charge42 = df42[(df42['Charge_Capacity']<= 1.03401)]

vc5 = charge5[(charge5['Voltage'] > 2.49999) & (charge5['Voltage'] < 3.31999) & (charge5['Charge_Capacity'] < 0.8)]
vc28 = charge28[(charge28['Voltage'] > 2.4999) & (charge28['Voltage'] < 3.31999) & (charge28['Charge_Capacity'] < 0.8)]
vc34 = charge34[(charge34['Voltage'] > 2.4999) & (charge34['Voltage'] < 3.31999) & (charge34['Charge_Capacity'] < 0.8)]
vc42 = charge42[(charge42['Voltage'] > 2.4999) & (charge42['Voltage'] < 3.31999)& (charge42['Charge_Capacity'] < 0.8)]

first_vc5=vc5.groupby('Cycle_Index').first().reset_index()
first_vct5=first_vc5.iloc[:, 2]

first_vc28=vc28.groupby('Cycle_Index').first().reset_index()
first_vct28=first_vc28.iloc[:, 2]

first_vc34=vc34.groupby('Cycle_Index').first().reset_index()
first_vct34=first_vc34.iloc[:, 2]

first_vc4=vc42.groupby('Cycle_Index').first().reset_index()
first_vct42=first_vc4.iloc[:, 2]

last_vc5=vc5.groupby('Cycle_Index').last().reset_index()
last_vct5=last_vc5.iloc[:, 2]

last_vc28=vc28.groupby('Cycle_Index').last().reset_index()
last_vct28=last_vc28.iloc[:, 2]
last_vc34=vc34.groupby('Cycle_Index').last().reset_index()
last_vct34=last_vc34.iloc[:, 2]
last_vc42=vc42.groupby('Cycle_Index').last().reset_index()
last_vct42=last_vc42.iloc[:, 2]

dys28=last_vct28-first_vct28
dys34=last_vct34-first_vct34
dys42=last_vct42-first_vct42
dys5=last_vct5-first_vct5


'''
plt.plot(dys34, label='ch42', color='g')
plt.plot(dys42, label='ch4', color='r')
plt.ylabel('time', fontsize = 142)
plt.xlabel('cycle', fontsize = 142)
plt.legend(loc='upper right')
plt.show()

pearson_corr42 = dys34.corr(soh34)
print("等压降时间：", pearson_corr42)
pearson_corr34 = dys42.corr(soh42)
print("等压降时间：", pearson_corr34)
'''
selected_columns = [1,5,6,7,14]
discharge34=discharge34.iloc[:, selected_columns]
discharge42=discharge42.iloc[:, selected_columns]
discharge28=discharge28.iloc[:, selected_columns]
discharge5=discharge5.iloc[:, selected_columns]

max_temp_idx34 = discharge34.groupby('Cycle_Index')['Temperature'].idxmax()
f34=discharge34.loc[max_temp_idx34].reset_index(drop=True)
max_Temperature34=f34.iloc[:, 4]
max_T_t34=f34.iloc[:, 0]

max_temp_idx42 = discharge42.groupby('Cycle_Index')['Temperature'].idxmax()
f42=discharge42.loc[max_temp_idx42].reset_index(drop=True)
max_Temperature42=f42.iloc[:, 4]
max_T_t42=f42.iloc[:, 0]

max_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmax()
f5=discharge5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 4]
max_T_t5=f5.iloc[:, 0]

max_temp_idx28 = discharge28.groupby('Cycle_Index')['Temperature'].idxmax()
f28=discharge28.loc[max_temp_idx28].reset_index(drop=True)
max_Temperature28=f28.iloc[:, 4]
max_T_t28=f28.iloc[:, 0]

first34=df34.groupby('Cycle_Index').first().reset_index()
first42=df42.groupby('Cycle_Index').first().reset_index()
first28=df28.groupby('Cycle_Index').first().reset_index()
first5=df5.groupby('Cycle_Index').first().reset_index()

first_time34=first34.iloc[:, 2]
first_time42=first42.iloc[:, 2]
first_time28=first28.iloc[:, 2]
first_time5=first5.iloc[:, 2]

maxt34=max_T_t34-first_time34
maxt42=max_T_t42-first_time42
maxt28=max_T_t28-first_time28
maxt5=max_T_t5-first_time5

plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( dyj5, '#6DBD44',  label='CH5')
plt.plot( dyj34, '#64C9D4',  label='CH34')
plt.plot( dyj42, '#EE2928',  label='CH42')
plt.plot( dyj28, '#A55BA4',  label='CH28')

plt.ylabel('Constant voltage time', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/mit_feature.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( dys5, '#6DBD44',  label='CH5')
plt.plot( dys34, '#64C9D4',  label='CH34')
plt.plot( dys42, '#EE2928',  label='CH42')
plt.plot( dys28, '#A55BA4',  label='CH28')

plt.ylabel('Rise voltage time', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/mit_feature1.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( maxt5, '#6DBD44',  label='CH5')
plt.plot( maxt34, '#64C9D4',  label='CH34')
plt.plot( maxt42, '#EE2928',  label='CH42')
plt.plot( maxt28, '#A55BA4',  label='CH28')

plt.ylabel('Max temperature time', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/mit_feature2.svg', dpi=300, bbox_inches='tight')
plt.show()

import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.rcParams['font.family'] = 'Times New Roman'
custom_colors = ['#6DBD44','#64C9D4', '#EE2928', '#A55BA4']

sns.kdeplot(dys34, label='CH34', fill=True, color=custom_colors[0])
sns.kdeplot(dys42, label='CH42', fill=True, color=custom_colors[1])
sns.kdeplot(dys28, label='CH28', fill=True, color=custom_colors[2])
sns.kdeplot(dys5, label='CH5', fill=True, color=custom_colors[3])
plt.xlabel('Feature Value',fontsize = 30)
plt.ylabel('Density',fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper left',  fontsize = 22,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/midu_MIT.svg', dpi=300, bbox_inches='tight')
plt.show()