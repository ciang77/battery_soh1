import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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



nasa75=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_13.csv')
pre1_17=nasa75.iloc[:, 2]

nasa76=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_5.csv')
pre17_1=nasa76.iloc[:,0]

nasa65=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_10.csv')
pre1_2=nasa65.iloc[:,1]

nasa67=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_12.csv')
pre2_1=nasa67.iloc[:,1]

nasa57=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_2.csv')
pre8_18=nasa57.iloc[:,2]

nasa56=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/tj18_tj8_2.csv')
pre18_8=nasa56.iloc[:, 0]

label17=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/act17.csv', header=None)
label1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/act1.csv', header=None)
label2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/act2.csv', header=None)
label351=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/act1.csv', header=None)
label18=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/act18.csv', header=None)
label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/act8.csv', header=None)

label17=label17.iloc[:, 0]
label1=label1.iloc[:, 0]
label2=label2.iloc[:, 0]
label351=label351.iloc[:, 0]
label18=label18.iloc[:, 0]
label8=label8.iloc[:, 0]

x17 = np.arange(len(pre1_17))
x1 = np.arange(len(pre17_1))
x2 = np.arange(len(pre1_2))
x351 = np.arange(len(pre2_1))
x18 = np.arange(len(pre8_18))
x8 = np.arange(len(pre18_8))

error17 = np.abs(pre1_17 - label17)
error1 = np.abs(pre17_1 - label1)
error2 = np.abs(pre1_2 - label2)
error351 = np.abs(pre2_1 - label351)
error18 = np.abs(pre8_18 - label18)
error8 = np.abs(pre18_8 - label8)





plt.figure(figsize=(8, 6))
plt.plot(x2,label2, '#EE6F68', label='Actual', linewidth=2)
plt.plot(x2,pre1_2, '#90CCC4', label='DA-GGN', linewidth=2)
#plt.fill_between(x2, pre1_2 - error2, pre1_2 + error2, color='#90CCC4', alpha=0.3, label='Error')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/NCA/1_2.svg', dpi=300, bbox_inches='tight')
plt.show()

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

# 曲线 1：深灰实线 + 空心圆点
plt.plot(label2, color='0.3', linestyle='-', marker='o', markevery=20,
         markersize=6, label='Actual', linewidth=2, markerfacecolor='none')

# 曲线 2：浅灰虚线 + 空心方块
plt.plot(pre1_2, color='0.6', linestyle='--', marker='s', markevery=20,
         markersize=6, label='DA-GGN', linewidth=2, markerfacecolor='none')

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

plt.legend(loc='lower left', fontsize=18, framealpha=0, handlelength=2)
plt.tick_params(axis='both', which='major', labelsize=18)

# 保存为矢量图 (灰度黑白)
plt.savefig('D:/desktop/nca_bw_gray.svg', dpi=300, bbox_inches='tight')
plt.show()