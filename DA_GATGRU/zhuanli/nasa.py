import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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



nasa75=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/b7_b5_41.csv')
pre75=nasa75.iloc[:, 0]

nasa76=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa76/b7_b6_16.csv')
pre76=nasa76.iloc[:,0]

nasa65=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa65/b6_b5_23.csv')
pre65=nasa65.iloc[:,1]

nasa67=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa67/b6_b7_13.csv')
pre67=nasa67.iloc[:,1]

nasa57=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa57/b5_b7_10.csv')
pre57=nasa57.iloc[:, 0]

nasa56=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa56/b5_b6_10.csv')
pre56=nasa56.iloc[:, 2]

label5=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/act5.csv', header=None)
label6=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa76/act6.csv', header=None)
label7=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa67/act7.csv', header=None)

label7=label7.iloc[:, 0]
label6=label6.iloc[:, 0]
label5=label5.iloc[:, 0]

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

# 曲线 1：深灰实线 + 空心圆点
plt.plot(label7, color='0.3', linestyle='-', marker='o', markevery=20,
         markersize=6, label='Actual', linewidth=2, markerfacecolor='none')

# 曲线 2：浅灰虚线 + 空心方块
plt.plot(pre67, color='0.6', linestyle='--', marker='s', markevery=20,
         markersize=6, label='DA-GGN', linewidth=2, markerfacecolor='none')

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

plt.legend(loc='lower left', fontsize=18, framealpha=0, handlelength=2)
plt.tick_params(axis='both', which='major', labelsize=18)

# 保存为矢量图 (灰度黑白)
plt.savefig('D:/desktop/nasa67_bw_gray.svg', dpi=300, bbox_inches='tight')
plt.show()

