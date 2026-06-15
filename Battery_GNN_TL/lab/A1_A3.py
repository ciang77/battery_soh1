import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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


channel1=pd.read_csv('D:/desktop/a1.csv', encoding='gbk')
channel2=pd.read_csv('D:/desktop/a2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/a3.csv', encoding='gbk')
channel4=pd.read_csv('D:/desktop/a4.csv', encoding='gbk')
channel5=pd.read_csv('D:/desktop/a5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/a6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/a7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/a8.csv', encoding='gbk')


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)


cap6=channel6[channel6['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(392)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)


cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)

selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]
cvt3 = cap6.iloc[:, selected_columns]
cvt4 = cap8.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]
v3= cvt3[(cvt3['电流(A)'] > 0)]
v4= cvt4[ (cvt4['电流(A)'] > 0)]


def time_to_seconds(time_str):
    hours, minutes, seconds = map(int, time_str.split(':'))
    return hours * 3600 + minutes * 60 + seconds

# 获取第三列 (time列)
time_column = v1.iloc[:, 1]
seconds_column = time_column.apply(time_to_seconds)
v1.iloc[:, 1] = seconds_column

time_column2 = v2.iloc[:, 1]
seconds_column2 = time_column2.apply(time_to_seconds)
v2.iloc[:, 1] = seconds_column2

time_column3 = v3.iloc[:, 1]
seconds_column3 = time_column3.apply(time_to_seconds)
v3.iloc[:, 1] = seconds_column3

time_column4 = v4.iloc[:, 1]
seconds_column4 = time_column4.apply(time_to_seconds)
v4.iloc[:, 1] = seconds_column4



last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:,1]

last_v3 = v3.groupby('循环号').last().reset_index()
last_vt3= last_v3.iloc[:,1]

last_v4 = v4.groupby('循环号').last().reset_index()
last_vt4= last_v4.iloc[:,1]

plt.figure(figsize=(8, 6))
plt.plot(last_vt1, '#6DBD44', label='A1', linewidth=2)
plt.plot(last_vt2, '#64C9D4', label='A3', linewidth=2)
plt.plot(last_vt3, '#EE2928', label='A6', linewidth=2)
plt.plot(last_vt4, '#A55BA4', label='A8', linewidth=2)

plt.ylabel('dyj', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

pearson_corr = last_vt4.corr(soh8)
print("等压降时间：", pearson_corr)
plt.figure(figsize=(8, 6))
plt.plot(last_vt1, '#6DBD44', label='A1', linewidth=2)
plt.plot(last_vt2, '#64C9D4', label='A3', linewidth=2)
plt.plot(last_vt3, '#EE2928', label='A6', linewidth=2)
plt.plot(last_vt4, '#A55BA4', label='A8', linewidth=2)

plt.ylabel('dyj', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

pearson_corr = last_vt4.corr(soh8)
print("等压降时间：", pearson_corr)