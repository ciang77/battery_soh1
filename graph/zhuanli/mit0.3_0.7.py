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
plt.rcParams['font.family'] = 'Times New Roman'

#####
mitsoh3=pd.read_csv('D:/desktop/result/mit/0.3_0.7/mitsoh0.3.csv')
mitsoh3=mitsoh3['Discharge_Capacity']

mitsoh34=pd.read_csv('D:/desktop/result/mit/0.3_0.7/mitsoh0.7.csv')
mitsoh34=mitsoh34['Discharge_Capacity']

mitsoh42=pd.read_csv('D:/desktop/result/mit/mitsoh42.csv')
mitsoh42=mitsoh42['Discharge_Capacity']

mitpre=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_1.csv')
mitpre=mitpre['Prediction']

mitpre1=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_9.csv')
mitpre1=mitpre1['Prediction']

mitpre2=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_11.csv')
mitpre2=mitpre2['Prediction']

mitpre3=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_16.csv')
mitpre3=mitpre3['Prediction']

mitpre4=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_18.csv')
mitpre4=mitpre4['Prediction']

mitpre5=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_19.csv')
mitpre5=mitpre5['Prediction']

mitpre6=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_13.csv')
mitpre6=mitpre6['Prediction']

mitpre7=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_14.csv')
mitpre7=mitpre7['Prediction']

mitpre8=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_15.csv')
mitpre8=mitpre8['Prediction']

mitpre9=pd.read_csv('D:/desktop/result/mit/0.3_0.7/test_pre_21.csv')
mitpre9=mitpre9['Prediction']
######


# 使用不同的线条样式和符号
train = len(mitsoh3)
pre = train + len(mitpre5)
plt.figure(figsize=(8, 6))

# 使用不同的线条样式和符号，并调整符号间距
line_1, = plt.plot(mitsoh42, 'k-o', label='Source', markevery=55)          # 实线加圆圈符号，每5个点标一个符号
line_2, = plt.plot(np.arange(len(mitsoh3), len(mitsoh3) + len(mitsoh34)), mitsoh34, 'gray', label='Target', markevery=55)  # 虚线加方形符号，每5个点标一个符号
line_3, = plt.plot(np.arange(train, pre), mitpre5, 'k', label='Prediction', )  # 点划线加三角符号，每5个点标一个符号
line_4, = plt.plot(mitsoh3,'gray',  marker='o', label='Fine-tuning Train',markevery=55) # 点线加菱形符号，每5个点标一个符号

plt.ylabel('SOH(%)', fontsize=30)
plt.xlabel('Cycle Num', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left', fontsize=25, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/mit34_30%.svg', dpi=300, bbox_inches='tight')
plt.show()



