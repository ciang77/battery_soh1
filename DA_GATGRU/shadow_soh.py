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


error7 = np.abs(pre7 - label8)
errorgruda = np.abs(gre_da - label8)
errorsinglegru = np.abs(single_gru - label8)
errorxiaorong = np.abs(xiaorong - label8)

x351 = np.arange(len(pre7))


plt.figure(figsize=(8, 6))

plt.plot(x351,xiaorong, '#BD7694', label='GGN', linewidth=2)
plt.plot(x351,single_gru, '#7FABD0', label='GRU', linewidth=2)
plt.plot(x351,label8, '#EE6F68', label='Actual', linewidth=2)
plt.plot(x351,gre_da, '#B5CD51', label='DA-GRU', linewidth=2)
plt.plot(x351,pre7, '#90CCC4', label='DA-GGN', linewidth=2)

plt.fill_between(x351, pre7 - error7, pre7 + error7, color='#90CCC4', alpha=0.2)
plt.fill_between(x351, xiaorong - errorxiaorong, xiaorong + errorxiaorong, color='#BD7694', alpha=0.2)
plt.fill_between(x351, single_gru - errorsinglegru, single_gru + errorsinglegru, color='#7FABD0', alpha=0.3 )
plt.fill_between(x351, gre_da - errorgruda, gre_da + errorsinglegru, color='#B5CD51', alpha=0.3)


plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)

#plt.savefig('D:/desktop/DA_GATGRU/NCA/nca_35/nca_xiaorong.svg', dpi=300, bbox_inches='tight')
plt.show()