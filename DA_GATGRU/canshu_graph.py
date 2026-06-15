import matplotlib.pyplot as plt
import numpy as np



#### mae
plt.figure(figsize=(8, 6))
# 假设您有五组数据
plt.rcParams['font.family'] = 'Times New Roman'

mae3 = [0.0053,	0.0037,	0.0168	,0.0089	,0.0134,	0.0124,	0.0076]
mae4 = [0.0062,	0.0048,	0.0171,	0.0104	,0.0139	,0.0133	,0.0089]
mae5 = [0.0061	,0.0043,	0.0191,	0.0101	,0.0153	,0.0143	,0.0089]
labels = ['0.3', '0.4','0.5','0.6','0.7','0.8','0.9', ]
x = np.arange(len(labels))

plt.plot(labels, mae3, marker='o', label='MAE', color='#EE6F68', linewidth=2)
plt.plot(labels, mae4, marker='o', label='RMSE', color='#90CCC4', linewidth=2)
plt.plot(labels, mae5, marker='o', label='MAPE', color='#BD7694', linewidth=2)

plt.xlabel('Alpha', fontsize=20)
plt.ylabel('Metrics', fontsize=20)
plt.xticks(x, labels)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()



# RMSE
plt.figure(figsize=(8, 6))
rmse3 = [0.0152,	0.0491	,0.0373	,0.0173,	0.0085,	0.0252	,0.0082]
rmse4 = [0.0188	,0.0519,	0.0434,	0.0237,	0.0120	,0.0304	,0.0109]
rmse5 = [0.0181,	0.0573,	0.0425,	0.0192,	0.0102,	0.0283,	0.0099]

plt.plot(labels, rmse3, marker='o', label='MAE', color='#EE6F68', linewidth=2)
plt.plot(labels,rmse4, marker='o', label='RMSE', color='#90CCC4', linewidth=2)
plt.plot(labels, rmse5, marker='o', label='MAPE', color='#BD7694', linewidth=2)

plt.xlabel('Alpha', fontsize=20)
plt.ylabel('Metrics', fontsize=20)
plt.xticks(x, labels)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/NASA_METRICS.svg', dpi=300, bbox_inches='tight')
plt.show()