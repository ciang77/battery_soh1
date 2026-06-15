



import matplotlib.pyplot as plt
import numpy as np

plt.rc('font', family='Times New Roman')

# 示例权重数据
num_nodes = 672
weights = np.random.rand(num_nodes)  # 生成随机权重作为示例

# 创建一个二维数组，每个节点对应一个值，y轴是固定的
weights_2d = np.expand_dims(weights, axis=0)  # 转换为二维数组，纵坐标固定为0


# 绘制热图
plt.figure(figsize=(10, 4))  # 调整图的大小以更好地显示横坐标
cax = plt.imshow(weights_2d, cmap='coolwarm', aspect='auto', interpolation='nearest')

# 去掉 y 轴刻度和标签
plt.yticks([])
plt.xticks(fontsize=20)
plt.xlabel('Node feature', fontsize=20)

# 添加颜色条并调整字体大小
cbar = plt.colorbar(cax, label='Weight')
cbar.ax.tick_params(labelsize=20)  # 设置颜色条刻度字体大小
cbar.ax.yaxis.label.set_size(20)
tick_interval = 200

plt.xticks(ticks=np.arange(0, num_nodes, tick_interval), labels=np.arange(0, num_nodes, tick_interval))
plt.tight_layout()
plt.savefig('D:/desktop/nca_gat.svg', dpi=300, bbox_inches='tight')
plt.show()
