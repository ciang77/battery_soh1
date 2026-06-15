import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm

# 11电池有问题的，584循环时间有问题

df = pd.read_csv('D:/desktop/ch4.csv')
df5 = pd.read_csv('D:/desktop/ch5.csv')
df28 = pd.read_csv('D:/desktop/ch28.csv')
df29 = pd.read_csv('D:/desktop/ch29.csv')

df = df[(df['Cycle_Index'] != 0) & (df['Cycle_Index'] != 796)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]
df28 = df28[(df28['Cycle_Index'] != 0) & (df28['Cycle_Index'] != 1146)]
df29 = df29[(df29['Cycle_Index'] != 0) & (df29['Cycle_Index'] != 1155)]

result = df.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()
result28 = df28.groupby('Cycle_Index').last().reset_index()
result29 = df29.groupby('Cycle_Index').last().reset_index()
# 计算SOH
capacity = result.iloc[:, 9]
first_element = capacity.iloc[0]
soh = (capacity / first_element)

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

capacity28 = result28.iloc[:, 9]
first_element28 = capacity28.iloc[0]
soh28 = (capacity28 / first_element28)

capacity29 = result29.iloc[:, 9]
first_element29 = capacity29.iloc[0]
soh29 = (capacity29 / first_element29)
'''
plt.plot(soh28, label='soh 28', color='r')
plt.plot(soh29, label='soh 29', color='g')
plt.ylabel('soh', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''

'''
plt.plot(capacity28, label='ch 28', color='r')
plt.plot(capacity29, label='ch 29', color='g')
plt.plot(capacity5, label='ch 5', color='b')
plt.plot(capacity, label='ch 4', color='k')
plt.ylabel('capacity', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''
df28 = df28.reset_index(drop=True)

cycle177 = df28[df28['Cycle_Index'] ==17]
current177 = cycle177.iloc[:, 6]
voltage177 = cycle177.iloc[:, 7]
temp177 = cycle177.iloc[:, 14]

cycle377 = df28[df28['Cycle_Index'] == 67]
cycle377 = cycle377.reset_index(drop=True)
current377 = cycle377.iloc[:, 6]
voltage377 = cycle377.iloc[:, 7]
temp377 = cycle377.iloc[:, 14]

cycle577 = df28[df28['Cycle_Index'] == 117]
cycle577 = cycle577.reset_index(drop=True)
current577 = cycle577.iloc[:, 6]
voltage577 = cycle577.iloc[:, 7]
temp577 = cycle577.iloc[:, 14]


cycle777 = df28[df28['Cycle_Index'] == 167]
cycle777 = cycle777.reset_index(drop=True)
current777 = cycle777.iloc[:, 6]
voltage777 = cycle777.iloc[:, 7]
temp777 = cycle777.iloc[:, 14]

'''
plt.rcParams['font.family'] = 'Times New Roman'
plt.figure(figsize=(8, 6))

x =cycle777.iloc[:, 7]
y =cycle777.iloc[:, 1]
y = y - y.min()

plt.plot(y, x,color= '#64C9D4')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Time', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/health_metrics3.svg', dpi=300, bbox_inches='tight')
plt.show()
'''

current177 = current177.reset_index(drop=True)
current377 = current377.reset_index(drop=True)
current577 = current577.reset_index(drop=True)
current777 = current777.reset_index(drop=True)

voltage177 = voltage177.reset_index(drop=True)
voltage377 = voltage377.reset_index(drop=True)
voltage577 = voltage577.reset_index(drop=True)
voltage777 = voltage777.reset_index(drop=True)

temp177 = temp177.reset_index(drop=True)
temp377 = temp377.reset_index(drop=True)
temp577 = temp577.reset_index(drop=True)
temp777 = temp777.reset_index(drop=True)
plt.rcParams['font.family'] = 'Times New Roman'

plt.figure(figsize=(8, 6))
plt.plot(temp177, '#6DBD44',label='cycle 17')
plt.plot(temp377,'#64C9D4', label='cycle 67')
plt.plot(temp577, '#EE2928',label='cycle 117')
plt.plot(temp777, '#A55BA4',label='cycle 307')
plt.ylabel('Temp', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper center', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_temp.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(current177, '#6DBD44',label='cycle 17')
plt.plot(current377,'#64C9D4', label='cycle 67')
plt.plot(current577, '#EE2928',label='cycle 117')
plt.plot(current777, '#A55BA4',label='cycle 307')
plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_current.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(voltage177, '#6DBD44',label='cycle 17')
plt.plot(voltage377,'#64C9D4', label='cycle 67')
plt.plot(voltage577, '#EE2928',label='cycle 117')
plt.plot(voltage777, '#A55BA4',label='cycle 307')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower center', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/metrics_voltage.svg', dpi=300, bbox_inches='tight')
plt.show()



