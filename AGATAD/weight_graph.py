import matplotlib.pyplot as plt
import numpy as np

# 示例数据
num_nodes = 300
weights_2d = np.random.rand(num_nodes, 1)  # 生成示例二维数据

# 创建图形和坐标轴
fig, ax = plt.subplots(figsize=(10, 6))  # 调整图的大小以适应数据

# 绘制热图
heatmap = ax.imshow(weights_2d.T, cmap='viridis', aspect='auto', interpolation='nearest')

# 设置图的标题和标签
ax.set_title('Weights Heatmap')
ax.set_xlabel('Node')
ax.set_yticks([])  # 去掉 y 轴刻度
ax.set_ylabel('')

# 添加颜色条并放置在图的上方
cbar = plt.colorbar(heatmap, ax=ax, orientation='vertical', pad=0.02)
cbar.set_label('Weight')

# 设置 x 轴的刻度
tick_interval = 30
plt.xticks(ticks=np.arange(0, 1, tick_interval), labels=np.arange(0, 1, tick_interval))

plt.show()

from torch_geometric.data import Data
