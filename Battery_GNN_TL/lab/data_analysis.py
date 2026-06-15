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


channel1=pd.read_csv('D:/desktop/lab/a1.csv', encoding='gbk')
channel2=pd.read_csv('D:/desktop/lab/a2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab/a3.csv', encoding='gbk')
channel4=pd.read_csv('D:/desktop/lab/a4.csv', encoding='gbk')
channel5=pd.read_csv('D:/desktop/lab/a5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab/a6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab/a7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab/a8.csv', encoding='gbk')


cap2=channel2[channel2['电流(A)']!=0]
cap2 = cap2.reset_index(drop=True)
result2 = cap2.groupby('循环号').last().reset_index()
capacity2=result2.iloc[:, 7]
capacity2=capacity2.head(499)
first_element2 = capacity2.iloc[0]
soh2 = (capacity2 / first_element2)

cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 7]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 7]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)

cap4=channel4[channel4['电流(A)']!=0]
cap4 = cap4.reset_index(drop=True)
result4 = cap4.groupby('循环号').last().reset_index()
capacity4=result4.iloc[:, 7]
capacity4=capacity4.head(318)
first_element4 = capacity4.iloc[0]
soh4 = (capacity4 / first_element4)

cap5=channel5[channel5['电流(A)']!=0]
cap5 = cap5.reset_index(drop=True)
result5 = cap5.groupby('循环号').last().reset_index()
capacity5=result5.iloc[:, 7]
capacity5=capacity5.head(394)
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

cap6=channel6[channel6['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 7]
capacity6=capacity6.head(392)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)

cap7=channel7[channel7['电流(A)']!=0]
cap7 = cap7.reset_index(drop=True)
result7 = cap7.groupby('循环号').last().reset_index()
capacity7=result7.iloc[:, 7]
capacity7=capacity7.head(353)
first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 7]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)


soh5.to_csv('D:/desktop/soh5.csv', index=False, header=False)
soh6.to_csv('D:/desktop/soh6.csv', index=False, header=False)
soh7.to_csv('D:/desktop/soh7.csv', index=False, header=False)
soh8.to_csv('D:/desktop/soh8.csv', index=False, header=False)







'''
plt.figure(figsize=(8, 6))

plt.plot(soh1, '#6DBD44', label='A1', linewidth=2)  # 蓝色
plt.plot(soh2, '#64C9D4', label='A2', linewidth=2)  # 绿色
plt.plot(soh3, '#EE2928', label='A3', linewidth=2)  # 红色
plt.plot(soh4, '#A55BA4', label='A4', linewidth=2)  # 青色

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
#plt.savefig('D:/desktop/SOH1.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))
plt.plot(soh5, '#6DBD44', label='A5', linewidth=2)  # 品红
plt.plot(soh6, '#64C9D4', label='A6', linewidth=2)  # 黄色
plt.plot(soh7, '#EE2928', label='A7', linewidth=2)  # 黑色
plt.plot(soh8, '#A55BA4', label='A8', linewidth=2)  # 橙色

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
#plt.savefig('D:/desktop/SOH2.svg', dpi=300, bbox_inches='tight')
plt.show()
'''
cycle7_1 = channel1[channel1['循环号'] ==50]
cycle7_2 = channel2[channel2['循环号'] ==50]

cycle7_1=cycle7_1[cycle7_1['电流(A)']!=0]
cycle7_2=cycle7_2[cycle7_2['电流(A)']!=0]

cycle7_1 = cycle7_1.reset_index(drop=True)
cycle7_2 = cycle7_2.reset_index(drop=True)

current7_1 = cycle7_1.iloc[:, 5]
voltage7_1 = cycle7_1.iloc[:, 6]

'''
###
current7_1 = cycle7_1.iloc[:, 5]
voltage7_1 = cycle7_1.iloc[:, 6]

fig, ax1 = plt.subplots(figsize=(8, 6))

# 绘制电压数据在左侧纵轴
ax1.plot(voltage7_1, 'r', label='Voltage', linewidth=1.5)
ax1.set_xlabel('Sampling Point', fontsize=20)
ax1.set_ylabel('Voltage', fontsize=20, color='k')
ax1.tick_params(axis='y', labelsize=20, colors='k')
ax1.tick_params(axis='x', labelsize=20)

# 设置电压数据的刻度，使其更加密集
ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax1.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))  # 次刻度


# 绘制电流数据在右侧纵轴
ax2 = ax1.twinx()
ax2.plot(current7_1, 'b', label='Current', linewidth=1.5)
ax2.set_ylabel('Current', fontsize=20, color='k')
ax2.tick_params(axis='y', labelsize=20, colors='k')
ax2.tick_params(axis='x', labelsize=20)

# 设置电流数据的刻度，使其更加密集
ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax2.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))  # 次刻度
#ax2.set_ylim(top=current77.max() + 0.3)

ax1.set_ylim(top=voltage7_1.max() * 1.1)
ax2.set_ylim(top=current7_1.max() * 1.2)
plt.tight_layout()


ax1.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0, 0))

# 设置第二个图例的位置在第一个图例上方
ax2.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0, 0.15))  # 调整 y 坐标使其在第一个图例上方


plt.savefig('D:/desktop/lab_current_voltage_1.svg', dpi=300, bbox_inches='tight')

plt.show()


current7_2 = cycle7_2.iloc[:, 5]
voltage7_2 = cycle7_2.iloc[:, 6]


fig2, ax1 = plt.subplots(figsize=(8, 6))



# 绘制电压数据在左侧纵轴
ax1.plot(voltage7_2, 'r', label='Voltage', linewidth=1.5)
ax1.set_xlabel('Sampling Point', fontsize=20)
ax1.set_ylabel('Voltage', fontsize=20, color='k')
ax1.tick_params(axis='y', labelsize=20, colors='k')
ax1.tick_params(axis='x', labelsize=20)

# 设置电压数据的刻度，使其更加密集
ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax1.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))  # 次刻度


# 绘制电流数据在右侧纵轴
ax2 = ax1.twinx()
ax2.plot(current7_2, 'b', label='Current', linewidth=1.5)
ax2.set_ylabel('Current', fontsize=20, color='k')
ax2.tick_params(axis='y', labelsize=20, colors='k')
ax2.tick_params(axis='x', labelsize=20)

# 设置电流数据的刻度，使其更加密集
ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=7))  # 主刻度
ax2.yaxis.set_minor_locator(plt.MaxNLocator(nbins=10))  # 次刻度
#ax2.set_ylim(top=current77.max() + 0.3)

ax1.set_ylim(top=voltage7_2.max() * 1.1)
ax2.set_ylim(top=current7_2.max() * 1.2)
plt.tight_layout()


ax1.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0, 0))

# 设置第二个图例的位置在第一个图例上方
ax2.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1,
           bbox_to_anchor=(0, 0.15))  # 调整 y 坐标使其在第一个图例上方

plt.savefig('D:/desktop/lab_current_voltage_2.svg', dpi=300, bbox_inches='tight')

plt.show()

'''
cycle7_117 = channel1[channel1['循环号'] ==100]
cycle7_117=cycle7_117[cycle7_117['电流(A)']!=0]
cycle7_117 = cycle7_117.reset_index(drop=True)

cycle7_127 = channel1[channel1['循环号'] ==150]
cycle7_127=cycle7_127[cycle7_127['电流(A)']!=0]
cycle7_127 = cycle7_127.reset_index(drop=True)

cycle7_137 = channel1[channel1['循环号'] ==200]
cycle7_137=cycle7_137[cycle7_137['电流(A)']!=0]
cycle7_137 = cycle7_137.reset_index(drop=True)

current7_117 = cycle7_117.iloc[:, 5]
voltage7_117 = cycle7_117.iloc[:, 6]

current7_127 = cycle7_127.iloc[:, 5]
voltage7_127 = cycle7_127.iloc[:, 6]

current7_137 = cycle7_137.iloc[:, 5]
voltage7_137 = cycle7_137.iloc[:, 6]

plt.figure(figsize=(8, 6))

plt.rcParams['font.family'] = 'Times New Roman'
plt.plot(current7_1, '#A55BA4',label='cycle 50', linewidth=1)
plt.plot(current7_117, '#EE2928',label='cycle 100', linewidth=1)
plt.plot(current7_127,'#64C9D4', label='cycle 150', linewidth=1)
plt.plot(current7_137, '#6DBD44',label='cycle 200', linewidth=1)
plt.ylabel('Current', fontsize = 20)
plt.xlabel('Sampling Point', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()

plt.savefig('D:/desktop/current.svg', dpi=300, bbox_inches='tight')
plt.show()



plt.figure(figsize=(8, 6))

plt.rcParams['font.family'] = 'Times New Roman'
plt.plot(voltage7_1, '#A55BA4',label='cycle 50', linewidth=1)
plt.plot(voltage7_117, '#EE2928',label='cycle 100', linewidth=1)
plt.plot(voltage7_127,'#64C9D4', label='cycle 150', linewidth=1)
plt.plot(voltage7_137, '#6DBD44',label='cycle 200', linewidth=1)
plt.ylabel('Voltage', fontsize = 20)
plt.xlabel('Sampling Point', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/voltage.svg', dpi=300, bbox_inches='tight')
plt.show()