
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'

# 示例数据：假设三个 series 分别代表 z 轴数据
series2 = np.array([0.0108, 0.0092, 0.0158, 0.0162, 0.0064, 0.0101])
series3 = np.array([0.0134, 0.0115, 0.0178, 0.0185, 0.0086, 0.0121])
series4 = np.array([0.0123, 0.0103, 0.0181, 0.0184, 0.0071, 0.0113])
# 合并为一个数组
Cooperation_rate = np.array([series2, series3, series4])
# 自定义 x 轴和 y 轴标签
x_labels = ['Task1', 'Task2', 'Task3', 'Task4', 'Task5', 'Task6']
x_indices =  np.array([1, 3, 5,7,9,11])
# 自定义 y 轴标签及对应的 y 坐标
y_labels = ['MAE', 'RMSE', 'MAPE']
y_indices = np.array([1, 3, 5])  # 手动调整 y 轴位置
# 创建网格
X, Y = np.meshgrid(x_indices, y_indices)

# 创建 3D 图形
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# 初始化用于图例的虚拟线条列表
legend_lines = []

# 绘制每条线并填充颜色平面
for i in range(Cooperation_rate.shape[0]):
    face_color = plt.cm.viridis(i / Cooperation_rate.shape[0])
    ax.plot(X[i], Y[i], Cooperation_rate[i], color='r')
    ax.plot(X[i], Y[i], np.zeros_like(Cooperation_rate[i]), color='gray', alpha=0.5)

    for j in range(len(x_indices) - 1):
        verts = [
            [X[i, j], Y[i, j], 0],
            [X[i, j + 1], Y[i, j + 1], 0],
            [X[i, j + 1], Y[i, j + 1], Cooperation_rate[i, j + 1]],
            [X[i, j], Y[i, j], Cooperation_rate[i, j]]
        ]
        poly = Poly3DCollection([verts], color=face_color, alpha=0.3)
        ax.add_collection3d(poly)

    legend_line = Line2D([0], [0], color=face_color, lw=4, label=f'Series {i + 1}')
    legend_lines.append(legend_line)

# 自定义 x 轴、y 轴和 z 轴刻度
ax.set_xticks(x_indices)
ax.set_xticklabels(x_labels, fontsize=20)
ax.set_yticks(y_indices)
ax.set_yticklabels(y_labels, fontsize=20)
ax.set_zticks(np.linspace(0, np.max(Cooperation_rate), num=5))
ax.set_zticklabels([f'{tick:.3f}' for tick in np.linspace(0, np.max(Cooperation_rate), num=5)], fontsize=20)

# 调整 y 轴范围来延长 y 轴坐标
ax.set_ylim(0, 6)  # 通过设置 ylim 扩展 y 轴范围
# 调整轴标签的偏移量
ax.xaxis.labelpad = 15
ax.yaxis.labelpad = 15
ax.zaxis.labelpad = 15

# 设置轴标签
plt.tight_layout()
#plt.savefig('D:/desktop/case_lab.svg', dpi=300, bbox_inches='tight')
plt.show()

