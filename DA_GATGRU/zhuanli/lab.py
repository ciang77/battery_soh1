import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'





# A1-A2
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A2/A1_A2_4.csv')
label2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A2/act2.csv', header=None)
label2=label2.iloc[:, 0]
pre12=nca18_8_4.iloc[:, 0]

# A1-A3
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre13=nca18_8_3.iloc[:, 2]
label3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/act3.csv', header=None)
label3=label3.iloc[:, 0]




#A2-A1
#nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A1/A2_A1_2.csv')
#pre21=nca18_8_1.iloc[:, 2]
label1=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A1/act1.csv', header=None)
label1=label1.iloc[:, 0]

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A1/A3_A1.csv')
pre21=nca18_8.iloc[:, 0]

#A2-A3
#nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A3/A2_A3_12.csv')
#pre23=nca18_8_2.iloc[:, 2]
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre23=nca18_8_2.iloc[:, 2]

#A3-A1

nca18_8_6=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A1/A3_A1_7.csv')
pre31=nca18_8_6.iloc[:,0]


#A3-A2
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A2/A3_A2_9.csv')
pre32=nca18_8_5.iloc[:,2]



plt.figure(figsize=(8, 6))
plt.plot(label1, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre31, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/DA_GATGRU/lab/task5.svg', dpi=300, bbox_inches='tight')
plt.show()

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

# 曲线 1：深灰实线 + 空心圆点
plt.plot(label1, color='0.3', linestyle='-', marker='o', markevery=20,
         markersize=6, label='Actual', linewidth=2, markerfacecolor='none')

# 曲线 2：浅灰虚线 + 空心方块
plt.plot(pre31, color='0.6', linestyle='--', marker='s', markevery=20,
         markersize=6, label='DA-GGN', linewidth=2, markerfacecolor='none')

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

plt.legend(loc='lower left', fontsize=18, framealpha=0, handlelength=2)
plt.tick_params(axis='both', which='major', labelsize=18)

# 保存为矢量图 (灰度黑白)
plt.savefig('D:/desktop/lab_bw_gray.svg', dpi=300, bbox_inches='tight')
plt.show()