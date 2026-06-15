import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_7.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_8.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_12.csv')
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_4.csv')
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_1.csv')
single_gru=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/gru.csv')
gre_da=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/gru_da1.csv')


xiaorong=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/xiaorong.csv')
xiaorong=xiaorong.iloc[:, 2]
label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/act1.csv', header=None)
label8=label8.iloc[:, 0]
single_gru=single_gru.iloc[:, 0]
gre_da=gre_da.iloc[:, 0]
pre7=nca18_8_1.iloc[:, 1]

ldyj35 = sm.nonparametric.lowess(xiaorong.values, xiaorong.index.values, frac=0.2)
xiaorong = pd.DataFrame(ldyj35, index=xiaorong.index, columns=['Index', 'Smoothed'])
xiaorong=xiaorong.iloc[:, 1]

ldyj34 = sm.nonparametric.lowess(pre7.values, pre7.index.values, frac=0.2)
sdyj34 = pd.DataFrame(ldyj34, index=pre7.index, columns=['Index', 'Smoothed'])
pre7=sdyj34.iloc[:, 1]


import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# Main plot
plt.figure(figsize=(8, 6))

# Plotting the data
plt.plot(xiaorong, '#BD7694', label='GGN', linewidth=2)
plt.plot(single_gru, '#7FABD0', label='GRU', linewidth=2)
plt.plot(label8, '#EE6F68', label='Actual', linewidth=2)
plt.plot(gre_da, '#B5CD51', label='DA-GRU', linewidth=2)
plt.plot(pre7, '#90CCC4', label='DA-GGN', linewidth=2)

# Labels and formatting
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)

# Inset
ax = plt.gca()
axins = inset_axes(ax, width="30%", height="30%", loc='upper right')

# Define the zoom-in area
x1, x2, y1, y2 = 200, 270, 0.86, 0.91  # Adjust these values according to your data range

# Plotting the zoom-in data
axins.plot(xiaorong[x1:x2], '#BD7694', linewidth=2)
axins.plot(single_gru[x1:x2], '#7FABD0', linewidth=2)
axins.plot(label8[x1:x2], '#EE6F68', linewidth=2)
axins.plot(gre_da[x1:x2], '#B5CD51', linewidth=2)
axins.plot(pre7[x1:x2], '#90CCC4', linewidth=2)

# Set labels and formatting for the inset
axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)
axins.tick_params(axis='both', which='major', labelsize=20)

# Mark the zoom-in area on the main plot
mark_inset(ax, axins, loc1=2, loc2=1, fc="none")
#plt.savefig('D:/desktop/DA_GATGRU/NCA/nca_35/nca_xiaorong.svg', dpi=300, bbox_inches='tight')
plt.show()




'''
adjust_value = label8[300]  # 获取第300个点的参考值

# 调整曲线数据：保持第300个点相同，其他不变


# 调整第300个点
pre7[300] = adjust_value
xiaorong[300] = adjust_value
single_gru[300] = adjust_value
gre_da[300] = adjust_value

# 绘制调整后的曲线
plt.figure(figsize=(8, 6))
plt.plot(range(300, 560), pre7[300:], '#6DBD44', label='DA-GGN')
plt.plot(range(300, 560), xiaorong[300:], '#EE2928', label='GGN')
plt.plot(label8, '#A55BA4', label='Actual')
plt.plot(range(300, 560), single_gru[300:], 'b', label='GRU')
plt.plot(range(300, 560), gre_da[300:], 'k', label='GRU-DA')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
#plt.savefig('D:/desktop/DA_GATGRU/NCA/nca_35/ncaxiaorong.svg', dpi=300, bbox_inches='tight')
plt.show()
'''

def make_negative_difference(lst, t_list):
    return [-abs(x - t) for x, t in zip(lst, t_list)]


t8_list = label8.tolist()

xr_diff = make_negative_difference(xiaorong, t8_list)
single_gru_diff = make_negative_difference(single_gru, t8_list)
gru_da_diff= make_negative_difference(gre_da, t8_list)
pre7_diff = make_negative_difference(pre7, t8_list)







plt.figure(figsize=(8, 6))

plt.plot(xiaorong, '#BD7694', label='GGN', linewidth=2)
plt.plot(single_gru, '#7FABD0', label='GRU', linewidth=2)
plt.plot(label8, '#EE6F68', label='Actual', linewidth=2)
plt.plot(gre_da, '#B5CD51', label='DA-GRU', linewidth=2)
plt.plot(pre7, '#90CCC4', label='DA-GGN', linewidth=2)

'''
plt.plot(xr_diff, '#BD7694')  # 误差曲线
plt.fill_between(range(len(xr_diff)), xr_diff, 0, where=[y < 0 for y in xr_diff], color='#BD7694', alpha=0.5, )

plt.plot(single_gru_diff, '#7FABD0')  # 误差曲线
plt.fill_between(range(len(single_gru_diff)), single_gru_diff, 0, where=[y < 0 for y in single_gru_diff], color='#7FABD0', alpha=0.5,)

plt.plot(gru_da_diff, '#B5CD51')  # 误差曲线
plt.fill_between(range(len(gru_da_diff)), gru_da_diff, 0, where=[y < 0 for y in gru_da_diff], color='#B5CD51', alpha=0.5, )

plt.plot(pre7_diff, '#90CCC4')  # 误差曲线
plt.fill_between(range(len(pre7_diff)), pre7_diff, 0, where=[y < 0 for y in pre7_diff], color='#90CCC4', alpha=0.5, )
'''

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)

#plt.savefig('D:/desktop/DA_GATGRU/NCA/nca_35/nca_xiaorong.svg', dpi=300, bbox_inches='tight')
plt.show()

# 指标


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))

rmse1=get_rmse(label8,xiaorong)
mae1=get_mae(label8,xiaorong)
ape1 = np.abs((label8 -xiaorong) / label8)
mape1 = np.mean(ape1) * 100
from sklearn.metrics import r2_score
r_squared1 = r2_score(label8,xiaorong)

rmse2=get_rmse(label8,single_gru)
mae2=get_mae(label8,single_gru)
ape2 = np.abs((label8 -single_gru) / label8)
mape2 = np.mean(ape2) * 100
from sklearn.metrics import r2_score
r_squared2 = r2_score(label8,single_gru)

rmse3=get_rmse(label8,gre_da)
mae3=get_mae(label8,gre_da)
ape3 = np.abs((label8 -gre_da) / label8)
mape3 = np.mean(ape3) * 100
from sklearn.metrics import r2_score
r_squared3 = r2_score(label8,gre_da)

rmse4=get_rmse(label8,pre7)
mae4=get_mae(label8,pre7)
ape4 = np.abs((label8 -pre7) / label8)
mape4 = np.mean(ape4) * 100

r_squared4 = r2_score(label8,pre7)
from sklearn.metrics import r2_score

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

plt.rcParams['font.family'] = 'Times New Roman'

# 读取数据
# 数据加载和处理略去，请根据需要调整

# 计算误差
def make_negative_difference(lst, t_list):
    return [-abs(x - t) for x, t in zip(lst, t_list)]

t8_list = label8.tolist()
xr_diff = make_negative_difference(xiaorong, t8_list)
single_gru_diff = make_negative_difference(single_gru, t8_list)
gru_da_diff = make_negative_difference(gre_da, t8_list)
pre7_diff = make_negative_difference(pre7, t8_list)

# 创建图形和主坐标轴
fig, ax1 = plt.subplots(figsize=(8, 6))

# 绘制数据曲线在左边 y 轴
ax1.plot(xiaorong, '#BD7694', label='GGN', linewidth=2)
ax1.plot(single_gru, '#7FABD0', label='GRU', linewidth=2)
ax1.plot(label8, '#EE6F68', label='Actual', linewidth=2)
ax1.plot(gre_da, '#B5CD51', label='DA-GRU', linewidth=2)
ax1.plot(pre7, '#90CCC4', label='DA-GGN', linewidth=2)

ax1.set_ylabel('SOH', fontsize=20)
ax1.set_xlabel('Cycle Number', fontsize=20)
ax1.tick_params(axis='both', which='major', labelsize=20)
ax1.legend(loc='upper right', fontsize=16, framealpha=0, handlelength=1, handleheight=1)

# 创建右边 y 轴
ax2 = ax1.twinx()

# 绘制误差曲线在右边 y 轴
ax2.plot(xr_diff, '#BD7694', linestyle='--', alpha=0.5)
ax2.fill_between(range(len(xr_diff)), xr_diff, 0, where=[y < 0 for y in xr_diff], color='#BD7694', alpha=0.4)

ax2.plot(single_gru_diff, '#7FABD0', linestyle='--', alpha=0.5)
ax2.fill_between(range(len(single_gru_diff)), single_gru_diff, 0, where=[y < 0 for y in single_gru_diff], color='#7FABD0', alpha=0.4)

ax2.plot(gru_da_diff, '#B5CD51', linestyle='--', alpha=0.5)
ax2.fill_between(range(len(gru_da_diff)), gru_da_diff, 0, where=[y < 0 for y in gru_da_diff], color='#B5CD51', alpha=0.4)

ax2.plot(pre7_diff, '#90CCC4', linestyle='--', alpha=0.5)
ax2.fill_between(range(len(pre7_diff)), pre7_diff, 0, where=[y < 0 for y in pre7_diff], color='#90CCC4', alpha=0.4)

ax2.set_ylabel('Error', fontsize=20)
ax2.tick_params(axis='y', labelsize=20)
ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))  # 主刻度
#ax2.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))
# 统一 x 轴
ax2.set_ylim(-0.1, 0.3)
plt.xticks(fontsize=20)

plt.show()

