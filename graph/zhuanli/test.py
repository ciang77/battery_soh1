import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

# 设置宋体字体属性
font_simsun = FontProperties(fname='C:/Windows/Fonts/simsun.ttc')

plt.figure(figsize=(8, 6))
plt.rcParams['font.family'] = 'Times New Roman'

# 假设您有五组数据
mae3 = [0.0063, 0.0087, 0.0040, 0.0081, 0.0043]
mae4 = [0.0105, 0.0112, 0.0057, 0.0073, 0.0060]
mae5 = [0.0189, 0.0213, 0.0069, 0.0135, 0.0068]
labels = ['B0005', 'B0018', 'CH5', 'CH28', 'CH34']
x = np.arange(len(labels))

# 绘制曲线
plt.plot(labels, mae3, marker='o', label='30% 微调训练', color='k')
plt.plot(labels, mae4, marker='s', label='40% 微调训练', color='k')
plt.plot(labels, mae5, marker='x', label='50% 微调训练', color='k')

# 使用宋体设置中文标签
plt.xlabel('电池编号', fontsize=30, fontproperties=font_simsun)
plt.ylabel('MAE', fontsize=30, fontproperties=font_simsun)
plt.xticks(x, labels, fontsize=30, fontproperties=font_simsun)
plt.yticks(fontsize=30, fontproperties=font_simsun)

# 设置图例
plt.legend(loc='upper right', fontsize=30, prop=font_simsun)

plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()

# 保存图像
#plt.savefig('D:/desktop/MAE.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))
plt.rcParams['font.family'] = 'Times New Roman'

mape3 = [0.0080	,0.0105	,0.0051	,0.0096,	0.0051]
mape4 = [0.0134	,0.0146	,0.0068	,0.0088,	0.0071]
mape5 = [0.0242	,0.0254,	0.0083,	0.0160,	0.0076]

plt.plot(labels, mape3, marker='o', label='30% 微调训练', color='k')
plt.plot(labels, mape4, marker='s', label='40% 微调训练', color='k')
plt.plot(labels, mape5, marker='x', label='50% 微调训练', color='k')
x = np.arange(len(labels))
# 使用宋体设置中文标签
plt.xlabel('电池编号', fontsize=30, fontproperties=font_simsun)
plt.ylabel('MAPE', fontsize=30, fontproperties=font_simsun)
plt.xticks(x, labels, fontsize=30, fontproperties=font_simsun)
plt.yticks(fontsize=30, fontproperties=font_simsun)

# 设置图例
plt.legend(loc='upper right', fontsize=30, prop=font_simsun)

plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/MAPE.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))
rmse3 = [0.0080	,0.0111,	0.0042,	0.0086	,0.0045]
rmse4 = [0.0134	,0.0142	,0.0059,	0.0078	,0.0063]
rmse5 = [0.0248	,0.0278	,0.0073,	0.0143,	0.0071]

plt.plot(labels, rmse3, marker='o', label='30% 微调训练', color='k')
plt.plot(labels, rmse4, marker='s', label='40% 微调训练', color='k')
plt.plot(labels, rmse5, marker='x', label='50% 微调训练', color='k')
x = np.arange(len(labels))
# 使用宋体设置中文标签
plt.xlabel('电池编号', fontsize=30, fontproperties=font_simsun)
plt.ylabel('RMSE', fontsize=30, fontproperties=font_simsun)
plt.xticks(x, labels, fontsize=30, fontproperties=font_simsun)
plt.yticks(fontsize=30, fontproperties=font_simsun)

# 设置图例
plt.legend(loc='upper right', fontsize=30, prop=font_simsun)

plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/RMSE.svg', dpi=300, bbox_inches='tight')
plt.show()
