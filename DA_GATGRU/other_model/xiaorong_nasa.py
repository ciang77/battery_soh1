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

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/b7_b5_41.csv')

xiaorong=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/b7_b5_32.csv')
xiaorong=xiaorong.iloc[:, 2]

label8=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/act5.csv', header=None)

label8=label8.iloc[:, 0]
pre7=nca18_8.iloc[:, 0]
single_gru=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/gru.csv')
single_gru=single_gru.iloc[:, 0]
gru_da=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/gru_da1.csv')
gru_da=gru_da.iloc[:, 0]


import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# 主图
plt.figure(figsize=(8, 6))

# 绘制数据
plt.plot(xiaorong, '#BD7694', label='GGN', linewidth=2)
plt.plot(single_gru, '#7FABD0', label='GRU', linewidth=2)
plt.plot(label8, '#EE6F68', label='Actual', linewidth=2)
plt.plot(gru_da, '#B5CD51', label='DA-GRU', linewidth=2)
plt.plot(pre7, '#90CCC4', label='DA-GGN', linewidth=2)

# 标签和格式
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)

# 获取当前坐标轴
ax = plt.gca()

# 插图
# 使用 inset_axes 创建插图，设置大小为主图的30%
axins = inset_axes(ax, width="30%", height="30%", loc='upper right')
# 定义放大区域
x1, x2, y1, y2 = 60,90, 0.77, 0.91  # 根据数据范围调整这些值

# 绘制插图的数据
axins.plot(xiaorong[x1:x2], '#BD7694', linewidth=2)
axins.plot(single_gru[x1:x2], '#7FABD0', linewidth=2)
axins.plot(label8[x1:x2], '#EE6F68', linewidth=2)
axins.plot(gru_da[x1:x2], '#B5CD51', linewidth=2)
axins.plot(pre7[x1:x2], '#90CCC4', linewidth=2)

# 设置插图的标签和格式
axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)
axins.tick_params(axis='both', which='major', labelsize=20)

# 在主图上标记放大区域
mark_inset(ax, axins, loc1=2, loc2=1, fc="none")

# 保存图形
plt.savefig('D:/desktop/DA_GATGRU/NASA/nasa75/nasa_xiaorong2.svg', dpi=300, bbox_inches='tight')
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

rmse3=get_rmse(label8,gru_da)
mae3=get_mae(label8,gru_da)
ape3 = np.abs((label8 -gru_da) / label8)
mape3 = np.mean(ape3) * 100
from sklearn.metrics import r2_score
r_squared3 = r2_score(label8,gru_da)

rmse4=get_rmse(label8,pre7)
mae4=get_mae(label8,pre7)
ape4 = np.abs((label8 -pre7) / label8)
mape4 = np.mean(ape4) * 100

r_squared4 = r2_score(label8,pre7)
from sklearn.metrics import r2_score
