# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.ticker import EngFormatter
#
# # 设置中文字体和负号显示
# plt.rcParams['font.family'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False
#
# # 数据
# data = {
#     'reverse_voltage': [-1, -2, -3, -4, -5, -6, -7, -8, -8.143],
#     'reverse_current': [0, 0, 0, -0.1, -0.4, -1.2, -2.9, -8.3, -10],
#     'forward_voltage': [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.667],
#     'forward_current': [0, 0.0002, 0.0012, 0.005, 0.022, 0.105, 0.532, 2.774, 5]
# }
#
# # 创建图形和坐标轴
# fig, ax = plt.subplots(figsize=(8, 6))
#
# # 绘制曲线
# ax.plot(data['reverse_voltage'], data['reverse_current'], 'b-', linewidth=2, label='反向特性')
# ax.plot(data['forward_voltage'], data['forward_current'], 'r-', linewidth=2, label='正向特性')
#
# # 特殊点注释
# ax.plot(-8.143, -10, 'bo', markersize=8)
# ax.annotate('反向击穿电压', xy=(-8.143, -10), xytext=(-6, -8),
#             arrowprops=dict(arrowstyle="->", color='blue'), fontsize=10, color='blue', ha='center')
# ax.plot(0.5, 0.022, 'ro', markersize=8)
# ax.annotate('正向导通电压', xy=(0.5, 0.022), xytext=(0.3, 2),
#             arrowprops=dict(arrowstyle="->", color='red'), fontsize=10, color='red', ha='center')
#
# # 坐标轴设置
# ax.spines['left'].set_position('zero')
# ax.spines['bottom'].set_position('zero')
# ax.spines['right'].set_color('none')
# ax.spines['top'].set_color('none')
#
# ax.set_xlabel('电压 U (V)', loc='right', fontsize=12)
# ax.set_ylabel('电流 I (mA)', loc='top', fontsize=12)
# ax.set_title('晶体二极管伏安特性曲线', pad=20, fontsize=16)
# ax.legend(loc='upper left', fontsize=12)
# ax.grid(True, linestyle='--', alpha=0.6)
#
# # 设置坐标轴范围
# ax.set_xlim(left=-10, right=2)
# ax.set_ylim(bottom=-15, top=6)
#
#
#
# # 使用工程刻度格式化
# ax.yaxis.set_major_formatter(EngFormatter(unit='mA'))
#
# # 文字说明
# ax.text(0.7, 0.9, '正向特性曲线', transform=ax.transAxes, ha='center', fontsize=12, color='red')
# ax.text(0.3, 0.1, '反向特性曲线', transform=ax.transAxes, ha='center', fontsize=12, color='blue')
#
# # 自动调整边距
# plt.tight_layout()
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, EngFormatter

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

data = {
    'reverse_voltage': [-1, -2, -3, -4, -5, -6, -7, -8, -8.143],
    'reverse_current': [0, 0, 0, -0.1, -0.4, -1.2, -2.9, -8.3, -10],
    'forward_voltage': [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.667],
    'forward_current': [0, 0.0002, 0.0012, 0.005, 0.022, 0.105, 0.532, 2.774, 5]
}

fig, ax = plt.subplots(figsize=(8,6))

# 定义自定义转换函数，把原始数据的电压映射到统一“视觉坐标”：
# 负轴[-10,0] -> [-5,0]
# 正轴[0,2]   -> [0,5]
def voltage_to_visual(x):
    x = np.array(x)
    visual = np.zeros_like(x, dtype=float)
    mask_neg = x <= 0
    mask_pos = x > 0
    # 线性映射负轴
    visual[mask_neg] = (x[mask_neg] / 10) * 5  # -10映射到-5，0映射到0
    # 线性映射正轴
    visual[mask_pos] = (x[mask_pos] / 2) * 5   # 0映射0，2映射5
    return visual

# 把数据点映射到视觉坐标
visual_reverse_voltage = voltage_to_visual(data['reverse_voltage'])
visual_forward_voltage = voltage_to_visual(data['forward_voltage'])

# 画图，x轴用视觉坐标，y轴用原始电流
ax.plot(visual_reverse_voltage, data['reverse_current'], 'b-', linewidth=2, label='反向特性')
ax.plot(visual_forward_voltage, data['forward_current'], 'r-', linewidth=2, label='正向特性')

# 特殊点
ax.plot(voltage_to_visual([-8.143]), [-10], 'bo', markersize=8)
ax.annotate('反向击穿电压', xy=(voltage_to_visual([-8.143])[0], -10), xytext=(-4, -8),
            arrowprops=dict(arrowstyle="->", color='blue'), fontsize=10, color='blue', ha='center')

ax.plot(voltage_to_visual([0.5]), [0.022], 'ro', markersize=8)
ax.annotate('正向导通电压', xy=(voltage_to_visual([0.5])[0], 0.022), xytext=(1, 2),
            arrowprops=dict(arrowstyle="->", color='red'), fontsize=10, color='red', ha='center')

# 设置视觉坐标轴范围
ax.set_xlim(-5, 5)
ax.set_ylim(-15, 6)

# 自定义刻度位置（视觉坐标）
neg_ticks_vis = np.linspace(-5, 0, 6)  # 5格负轴
pos_ticks_vis = np.linspace(0, 5, 6)   # 5格正轴
all_ticks_vis = np.concatenate([neg_ticks_vis, pos_ticks_vis[1:]])

ax.xaxis.set_major_locator(FixedLocator(all_ticks_vis))

# 自定义刻度标签，映射回电压实际值
neg_ticks_label = np.linspace(-10, 0, 6)
pos_ticks_label = np.linspace(0, 2, 6)
all_ticks_label = [f'{x:.1f}' for x in np.concatenate([neg_ticks_label, pos_ticks_label[1:]])]

ax.xaxis.set_major_formatter(FixedFormatter(all_ticks_label))

ax.set_xlabel('电压 U (V)', fontsize=12)
ax.set_ylabel('电流 I (mA)', fontsize=12)
ax.set_title('晶体二极管伏安特性曲线', pad=20, fontsize=16)
ax.legend(loc='upper left', fontsize=12)
ax.grid(True, linestyle='--', alpha=0.6)

# 纵轴用工程单位格式化
ax.yaxis.set_major_formatter(EngFormatter(unit='mA'))

# 文字说明
ax.text(0.7, 0.9, '正向特性曲线', transform=ax.transAxes, ha='center', fontsize=12, color='red')
ax.text(0.3, 0.1, '反向特性曲线', transform=ax.transAxes, ha='center', fontsize=12, color='blue')

plt.tight_layout()
plt.show()

