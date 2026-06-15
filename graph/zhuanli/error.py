import matplotlib.pyplot as plt
import numpy as np
'''
plt.figure(figsize=(8, 6))
# 假设您有五组数据
plt.rcParams['font.family'] = 'Times New Roman'
#rs3 = [0.9867, 0.9346, 0.6618]
rs4 = [0.0063, 0.0087, 0.0040,0.0081,0.0043]
rs5 = [0.0080, 0.0105,0.0051,0.0096,0.0051]
rs6=[0.0080,  0.0111, 0.0042,0.0086,0.0045]

labels = ['B0005', 'B0018', 'CH5', 'CH28', 'CH34', ]
x = np.arange(len(labels))
width = 0.15  # 柱状图的宽度
plt.bar(x +width, rs6, width=width, label='mape',color='#6DBD44')
plt.bar(x - width, rs4, width=width, label='mae',color='#64C9D4')
plt.bar(x, rs5, width=width, label='rmse',color='#A55BA4')
plt.xlabel('Metrics',fontsize = 30)
plt.ylabel('Finetune Percentage',fontsize = 30)
plt.xticks(x, labels)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper center',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''


# R方
import numpy as np
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

# Data
r3 = [0.9867, 0.9599, 0.9840, 0.9488, 0.9788]
r4 = [0.9346, 0.8692, 0.9717, 0.9574, 0.9596]


# Labels
labels = ['CNN+LSTM+GRU', 'VI-MCD-BNN', 'MGCN', 'CGCN', 'Proposed']

# Width of bars
bar_width = 0.25

# Positions of bars on X-axis
r3_pos = np.arange(len(labels))
r4_pos = [x + bar_width for x in r3_pos]
r5_pos = [x + bar_width*2 for x in r3_pos]

# Plotting bars
plt.bar(r3_pos, r3, color='#64C9D4', width=bar_width, label='30% finetune train')
plt.bar(r4_pos, r4, color='#A55BA4', width=bar_width, label='40% finetune train')


# Adding labels
plt.xlabel('Battery', fontsize=18)
plt.ylabel('R^2', fontsize=18)
plt.xticks([r + bar_width for r in range(len(labels))], labels)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower right', fontsize=14, framealpha=0, handlelength=1, handleheight=1)
plt.tight_layout()
plt.show()




#### mae
plt.figure(figsize=(8, 6))
# 假设您有五组数据
plt.rcParams['font.family'] = 'Times New Roman'

mae3 = [0.0063, 0.0087, 0.0040,0.0081,0.0043]
mae4 = [0.0105, 0.0112, 0.0057,0.0073,0.0060]
mae5 = [0.0189, 0.0213, 0.0069,0.0135,0.0068]
labels = ['B0005', 'B0018', 'CH5', 'CH28', 'CH34', ]
x = np.arange(len(labels))

plt.plot(labels, mae3, marker='o', label='30% finrtune train', color='k')
plt.plot(labels, mae4, marker='s', label='40% finrtune train', color='k')
plt.plot(labels, mae5, marker='x', label='50% finrtune train', color='k')

plt.xlabel('Battery', fontsize=30)
plt.ylabel('MAE', fontsize=30)
plt.xticks(x, labels)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/MAE.svg', dpi=300, bbox_inches='tight')
plt.show()


# mape
plt.figure(figsize=(8, 6))
# 假设您有五组数据
plt.rcParams['font.family'] = 'Times New Roman'
mape3 = [0.0080	,0.0105	,0.0051	,0.0096,	0.0051]
mape4 = [0.0134	,0.0146	,0.0068	,0.0088,	0.0071]
mape5 = [0.0242	,0.0254,	0.0083,	0.0160,	0.0076]

plt.plot(labels, mape3, marker='o', label='30% finrtune train', color='k')
plt.plot(labels, mape4, marker='s', label='40% finrtune train', color='k')
plt.plot(labels, mape5, marker='x', label='50% finrtune train', color='k')

plt.xlabel('Battery', fontsize=30)
plt.ylabel('MAPE', fontsize=30)
plt.xticks(x, labels)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/MAPE.svg', dpi=300, bbox_inches='tight')
plt.show()
# RMSE
plt.figure(figsize=(8, 6))
rmse3 = [0.0080	,0.0111,	0.0042,	0.0086	,0.0045]
rmse4 = [0.0134	,0.0142	,0.0059,	0.0078	,0.0063]
rmse5 = [0.0248	,0.0278	,0.0073,	0.0143,	0.0071]

plt.plot(labels, rmse3, marker='o', label='30% finrtune train', color='k')
plt.plot(labels, rmse4, marker='s', label='40% finrtune train', color='k')
plt.plot(labels, rmse5, marker='x', label='50% finrtune train', color='k')

plt.xlabel('Battery', fontsize=30)
plt.ylabel('RMSE', fontsize=30)
plt.xticks(x, labels)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='upper right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/RMSE.svg', dpi=300, bbox_inches='tight')
plt.show()

# R方
plt.figure(figsize=(8, 6))
r3 = [0.9867,	0.9599,	0.9840,	0.9488,	0.9788]
r4 = [0.9346,	0.8692,	0.9717,	0.9574,	0.9596]
r5 = [0.6618,	0.0579,	0.9518,	0.8636,	0.9509]

plt.plot(labels, r3, marker='o', label='30% finrtune train', color='k')
plt.plot(labels, r4, marker='s', label='40% finrtune train', color='k')
plt.plot(labels, r5, marker='x', label='50% finrtune train', color='k')

plt.xlabel('Battery', fontsize=30)
plt.ylabel('R^2', fontsize=30)
plt.xticks(x, labels)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
