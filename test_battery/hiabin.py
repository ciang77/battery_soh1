import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 中文字体
plt.rcParams['axes.unicode_minus'] = False  # 负号正常显示

# 参数
T0 = 77.82  # ℃
T = 93  # ℃
alpha_0 = 2.66e5
alpha_11 = -3.53e8
alpha_111 = 1.91e10

# 极化范围
P = np.linspace(-1.5, 1.5, 500)

# 计算自由能 G
G = alpha_0 * (T - T0) * P**2 + alpha_11 * P**4 + alpha_111 * P**6

# 画图
fig, ax = plt.subplots(figsize=(9,6))

ax.plot(P, G, color='#1f77b4', linewidth=2.5, label=f'T = {T}℃')

# 标题和标签
ax.set_title('自由能曲线 G vs 极化 P', fontsize=18, )
ax.set_xlabel('极化 P (C/m²)', fontsize=14, )
ax.set_ylabel('自由能 G (Pa)', fontsize=14, )

# 网格
ax.grid(which='major', linestyle='--', linewidth=0.8, alpha=0.7)
ax.grid(which='minor', linestyle=':', linewidth=0.5, alpha=0.5)
ax.minorticks_on()

# 坐标轴刻度字体大小
ax.tick_params(axis='both', which='major', labelsize=12)
ax.tick_params(axis='both', which='minor', labelsize=10)

# 纵轴科学计数法显示
ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

# 图例美化
legend = ax.legend(frameon=True, fontsize=12, loc='upper center')
legend.get_frame().set_edgecolor('black')
legend.get_frame().set_alpha(0.9)

# 边框线宽加粗
for spine in ax.spines.values():
    spine.set_linewidth(1.2)

plt.tight_layout()
plt.show()

