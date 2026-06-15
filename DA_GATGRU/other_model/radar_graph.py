import numpy as np
import matplotlib.pyplot as plt

# 示例数据，假设有四组数据，每组有四个维度
data = {
    'group1': [4, 2, 5, 3],
    'group2': [3, 3, 3, 2],
    'group3': [2, 4, 3, 4],
    'group4': [5, 3, 4, 5],
}

# 从数据中提取标签和数值
labels = np.array(['A', 'B', 'C', 'D'])  # 轴标签
num_vars = len(labels)

# 创建雷达图
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()  # 角度
angles += angles[:1]  # 闭合图形

# 设置图形
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

# 绘制每组数据
for key, values in data.items():
    values += values[:1]  # 闭合图形
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=key)  # 只绘制线条

# 设置径向刻度
ax.set_rgrids([1, 2, 3, 4, 5], labels=['1', '2', '3', '4', '5'], angle=0, fontsize=10, color="grey")

# 设置 x 轴标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)

# 添加图例
plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))

# 显示图形
plt.title('Radar Chart with Axis Scales')
plt.show()
