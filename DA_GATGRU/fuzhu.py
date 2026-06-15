
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection



# 示例数据
A1 = np.array([0, 1, 2, 3, 4, 5])
Rounds = np.array([0, 2, 4, 6, 8, 10, 12, 14])
Cooperation_rate = np.array([
    [0.2, 0.24, 0.34, 0.38, 0.43, 0.44, 0.50, 0.61],
    [0.21, 0.40, 0.38, 0.40, 0.43, 0.60, 0.72, 0.75],
    [0.22, 0.43, 0.44, 0.44, 0.60, 0.77, 0.84, 0.92],
    [0.23, 0.42, 0.44, 0.43, 0.60, 0.77, 0.86, 0.93],
    [0.25, 0.40, 0.44, 0.43, 0.61, 0.77, 0.88, 0.93],
    [0.21, 0.38, 0.42, 0.43, 0.60, 0.72, 0.84, 0.93]
])

# 创建网格
X, Y = np.meshgrid(Rounds, A1)

# 创建3D图
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# 绘制每条线并填充颜色平面
for i in range(Cooperation_rate.shape[0]):
    # 绘制线条
    ax.plot(Y[i], X[i], Cooperation_rate[i], color='blue')

    # 绘制线条与基准平面的连接线
    ax.plot(Y[i], X[i], np.zeros_like(Cooperation_rate[i]), color='gray', alpha=0.5)

    # 在线条与基准平面之间创建有颜色的平面
    for j in range(len(Rounds) - 1):
        verts = [
            [Y[i, j], X[i, j], 0],                          # 基准面上的点
            [Y[i, j + 1], X[i, j + 1], 0],                  # 基准面上的点
            [Y[i, j + 1], X[i, j + 1], Cooperation_rate[i, j + 1]],  # 曲线上点
            [Y[i, j], X[i, j], Cooperation_rate[i, j]]      # 曲线上点
        ]
        # 添加多边形并设置颜色
        poly = Poly3DCollection([verts], color=plt.cm.viridis(i / Cooperation_rate.shape[0]), alpha=0.3)
        ax.add_collection3d(poly)

    # 注释每个点的数值，并稍微偏移以避免重叠
    for j in range(Cooperation_rate.shape[1]):
        ax.text(Y[i, j], X[i, j], Cooperation_rate[i, j] + 0.03,
                f'{Cooperation_rate[i, j]:.2f}', color='black', ha='center')

# 用灰色虚线连接不同线条之间的对应点
for j in range(Cooperation_rate.shape[1]):
    ax.plot(Y[:, j], X[:, j], Cooperation_rate[:, j], linestyle='--', color='gray')

# 设置坐标轴标签
ax.set_xlabel('Y Axis')
ax.set_ylabel('X Axis')
ax.set_zlabel('Cooperation Rate')

plt.title('3D Line Plot with Colored Filled Planes')
plt.show()
'''

'''
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'

# 示例数据：假设三个 series 分别代表 z 轴数据
series2 = np.array([0.0086, 0.0157, 0.0156, 0.0085, 0.0170, 0.0170])
series3 = np.array([0.0120, 0.0207, 0.0209, 0.0111, 0.0203, 0.0209])
series4 = np.array([0.0103, 0.0284, 0.0208, 0.0098, 0.0207, 0.0195])

# 合并为一个数组
Cooperation_rate = np.array([series2, series3, series4])

# 自定义 x 轴和 y 轴标签
x_labels = ['Case1', 'Case2', 'Case3', 'Case4', 'Case5', 'Case6']  # 自定义的字符串标签
x_indices = np.arange(len(x_labels))  # x 轴的索引
y_labels = ['MAE', 'RMSE', 'MAPE']
y_indices = np.linspace(0, len(y_labels) - 1, len(y_labels))  # 平均间隔分布 y 轴坐标

# 创建网格
X, Y = np.meshgrid(x_indices, y_indices)

# 创建3D图形
fig = plt.figure(figsize=(12, 10))  # 设置图形大小
ax = fig.add_subplot(111, projection='3d')

# 初始化用于图例的虚拟线条列表
legend_lines = []

# 绘制每条线并填充颜色平面
for i in range(Cooperation_rate.shape[0]):
    # 颜色设置为与平面的颜色一致
    face_color = plt.cm.viridis(i / Cooperation_rate.shape[0])

    # 绘制线条
    ax.plot(X[i], Y[i], Cooperation_rate[i], color='r')  # 不需要标签

    # 绘制线条与基准平面的连接线
    ax.plot(X[i], Y[i], np.zeros_like(Cooperation_rate[i]), color='gray', alpha=0.5)

    # 在线条与基准平面之间创建有颜色的平面
    for j in range(len(x_indices) - 1):
        verts = [
            [X[i, j], Y[i, j], 0],  # 基准面上的点
            [X[i, j + 1], Y[i, j + 1], 0],  # 基准面上的点
            [X[i, j + 1], Y[i, j + 1], Cooperation_rate[i, j + 1]],  # 曲线上点
            [X[i, j], Y[i, j], Cooperation_rate[i, j]]  # 曲线上点
        ]
        # 添加多边形并设置颜色
        poly = Poly3DCollection([verts], color=face_color, alpha=0.3)
        ax.add_collection3d(poly)

    # 创建与平面颜色一致的虚拟图例条目
    legend_line = Line2D([0], [0], color=face_color, lw=4, label=f'Series {i + 1}')
    legend_lines.append(legend_line)


# 自定义 x 轴、y 轴和 z 轴刻度
ax.set_xticks(x_indices)
ax.set_xticklabels(x_labels, fontsize=20)
ax.set_yticks(y_indices)
ax.set_yticklabels(y_labels, fontsize=20)
ax.set_zticks(np.linspace(0, np.max(Cooperation_rate), num=5))  # 设置 z 轴刻度
ax.set_zticklabels([f'{tick:.2f}' for tick in np.linspace(0, np.max(Cooperation_rate), num=5)], fontsize=20)


#plt.legend(handles=legend_lines, loc='upper left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
#plt.savefig('D:/desktop/case.svg', dpi=300, bbox_inches='tight')
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'

# 示例数据：假设三个 series 分别代表 z 轴数据
series2 = np.array([0.0086, 0.0157, 0.0156, 0.0085, 0.0170, 0.0170])
series3 = np.array([0.0120, 0.0207, 0.0209, 0.0111, 0.0203, 0.0209])
series4 = np.array([0.0103, 0.0284, 0.0208, 0.0098, 0.0207, 0.0195])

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
plt.savefig('D:/desktop/case_nasa.svg', dpi=300, bbox_inches='tight')
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'

# 示例数据：假设三个 series 分别代表 z 轴数据
series2 = np.array([0.0063,	0.0115,	0.0052,0.0067,0.0050,	0.0062])
series3 = np.array([0.0077,	0.0147,	0.0062,	0.0079,	0.0059	,0.0075])
series4 = np.array([0.0070,	0.0127,0.0060	,0.0077,	0.0060,	0.0074])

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
plt.savefig('D:/desktop/case_nca.svg', dpi=300, bbox_inches='tight')
plt.show()


