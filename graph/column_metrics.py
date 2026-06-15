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



#### mae
plt.figure(figsize=(10, 8))
# 假设您有五组数据
plt.rcParams['font.family'] = 'Times New Roman'

mae3 = [0.0063, 0.0087, 0.0040,0.0081,0.0043,0.0115,0.0085,0.0072]
mae4 = [0.0105, 0.0112, 0.0057,0.0073,0.0060,0.0122,0.0099,0.0081]
mae5 = [0.0189, 0.0213, 0.0069,0.0135,0.0068,0.0145,0.0121,0.0093]
labels = ['B0005', 'B0018', 'CH5', 'CH28', 'CH34','CS2-35','CS2-36','CS2-38' ]
x = np.arange(len(labels))

plt.plot(labels, mae3, marker='o', label='30% finrtune train', color='#64C9D4')
plt.plot(labels, mae4, marker='o', label='40% finrtune train', color='#A55BA4')
plt.plot(labels, mae5, marker='o', label='50% finrtune train', color='#6DBD44')

plt.xlabel('Battery', fontsize=20)
plt.ylabel('MAE', fontsize=20)
plt.xticks(x, labels)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/MAE.svg', dpi=300, bbox_inches='tight')
plt.show()


# mape
# plt.figure(figsize=(10, 8))
# # 假设您有五组数据
# plt.rcParams['font.family'] = 'Times New Roman'
# mape3 = [0.0080	,0.0105	,0.0051	,0.0096,	0.0051]
# mape4 = [0.0134	,0.0146	,0.0068	,0.0088,	0.0071]
# mape5 = [0.0242	,0.0254,	0.0083,	0.0160,	0.0076]
#
# plt.plot(labels, mape3, marker='o', label='30% finrtune train', color='#64C9D4')
# plt.plot(labels, mape4, marker='o', label='40% finrtune train', color='#A55BA4')
# plt.plot(labels, mape5, marker='o', label='50% finrtune train', color='#6DBD44')
#
# plt.xlabel('Battery', fontsize=20)
# plt.ylabel('MAPE', fontsize=20)
# plt.xticks(x, labels)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='upper right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.tight_layout()
# # plt.savefig('D:/desktop/MAPE.svg', dpi=300, bbox_inches='tight')
# plt.show()
# RMSE
plt.figure(figsize=(10, 8))
rmse3 = [0.0080	,0.0111,	0.0042,	0.0086	,0.0045,0.0114,0.0076,0.0065]
rmse4 = [0.0134	,0.0142	,0.0059,	0.0078	,0.0063,0.0125,0.0084,0.0069]
rmse5 = [0.0248	,0.0278	,0.0073,	0.0143,	0.0071,0.0141,0.0098,0.0082]

plt.plot(labels, rmse3, marker='o', label='30% finrtune train', color='#64C9D4')
plt.plot(labels, rmse4, marker='o', label='40% finrtune train', color='#A55BA4')
plt.plot(labels, rmse5, marker='o', label='50% finrtune train', color='#6DBD44')

plt.xlabel('Battery', fontsize=20)
plt.ylabel('RMSE', fontsize=20)
plt.xticks(x, labels)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/mape.svg', dpi=300, bbox_inches='tight')
plt.show()

# R方
plt.figure(figsize=(8, 6))
r3 = [0.9867,	0.9599,	0.9840,	0.9488,	0.9788]
r4 = [0.9346,	0.8692,	0.9717,	0.9574,	0.9596]
r5 = [0.6618,	0.0579,	0.9518,	0.8636,	0.9509]

plt.plot(labels, r3, marker='o', label='30% finrtune train', color='#64C9D4')
plt.plot(labels, r4, marker='o', label='40% finrtune train', color='#A55BA4')
plt.plot(labels, r5, marker='o', label='50% finrtune train', color='#6DBD44')

plt.xlabel('Battery', fontsize=30)
plt.ylabel('R^2', fontsize=30)
plt.xticks(x, labels)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower right',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
