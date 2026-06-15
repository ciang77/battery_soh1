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

def voltage_to_visual(x):
    x = np.array(x)
    visual = np.zeros_like(x, dtype=float)
    mask_neg = x <= 0
    mask_pos = x > 0
    # 负轴[-10,0] -> [-5,0]
    visual[mask_neg] = (x[mask_neg] / 10) * 5
    # 正轴[0,2] -> [0,5]
    visual[mask_pos] = (x[mask_pos] / 2) * 5
    return visual

def current_to_visual(y):
    y = np.array(y)
    visual = np.zeros_like(y, dtype=float)
    mask_neg = y <= 0
    mask_pos = y > 0
    # 负轴[-15,0] -> [-7.5,0]
    visual[mask_neg] = (y[mask_neg] / 15) * 7.5
    # 正轴[0,6] -> [0,7.5]
    visual[mask_pos] = (y[mask_pos] / 6) * 7.5
    return visual

visual_reverse_voltage = voltage_to_visual(data['reverse_voltage'])
visual_forward_voltage = voltage_to_visual(data['forward_voltage'])

visual_reverse_current = current_to_visual(data['reverse_current'])
visual_forward_current = current_to_visual(data['forward_current'])

ax.plot(visual_reverse_voltage, visual_reverse_current, 'b-', linewidth=2, label='反向特性曲线')
ax.plot(visual_forward_voltage, visual_forward_current, 'r-', linewidth=2, label='正向特性曲线')

# ax.plot(voltage_to_visual([-8.143]), current_to_visual([-10]), 'bo', markersize=8)
# ax.annotate('反向击穿电压', xy=(voltage_to_visual([-8.143])[0], current_to_visual([-10])[0]), xytext=(-4, -5),
#             arrowprops=dict(arrowstyle="->", color='blue'), fontsize=10, color='blue', ha='center')
#
# ax.plot(voltage_to_visual([0.5]), current_to_visual([0.022]), 'ro', markersize=8)
# ax.annotate('正向导通电压', xy=(voltage_to_visual([0.5])[0], current_to_visual([0.022])[0]), xytext=(1, 3),
#             arrowprops=dict(arrowstyle="->", color='red'), fontsize=10, color='red', ha='center')

# 设置视觉坐标轴范围
ax.set_xlim(-5, 5)
ax.set_ylim(-7.5, 7.5)

# x 轴刻度（和之前一样）
neg_ticks_vis_x = np.linspace(-5, 0, 6)
pos_ticks_vis_x = np.linspace(0, 5, 6)
all_ticks_vis_x = np.concatenate([neg_ticks_vis_x, pos_ticks_vis_x[1:]])
ax.xaxis.set_major_locator(FixedLocator(all_ticks_vis_x))

neg_ticks_label_x = np.linspace(-10, 0, 6)
pos_ticks_label_x = np.linspace(0, 2, 6)
all_ticks_label_x = [f'{x:.1f}' for x in np.concatenate([neg_ticks_label_x, pos_ticks_label_x[1:]])]
ax.xaxis.set_major_formatter(FixedFormatter(all_ticks_label_x))

# y 轴刻度
neg_ticks_vis_y = np.linspace(-7.5, 0, 6)
pos_ticks_vis_y = np.linspace(0, 7.5, 6)
all_ticks_vis_y = np.concatenate([neg_ticks_vis_y, pos_ticks_vis_y[1:]])
ax.yaxis.set_major_locator(FixedLocator(all_ticks_vis_y))

neg_ticks_label_y = np.linspace(-15, 0, 6)
pos_ticks_label_y = np.linspace(0, 6, 6)
all_ticks_label_y = [f'{y:.1f}' for y in np.concatenate([neg_ticks_label_y, pos_ticks_label_y[1:]])]
ax.yaxis.set_major_formatter(FixedFormatter(all_ticks_label_y))

# 坐标轴脊柱
ax.spines['left'].set_position(('data', 0))
ax.spines['bottom'].set_position(('data', 0))
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

ax.set_xlabel('电压 U (V)', fontsize=12, loc='right', labelpad=10)

# 设置y轴标签，位置调整到顶部靠近左侧点附近
ax.set_ylabel('电流 I (mA)', fontsize=12, loc='top', labelpad=10)

ax.set_title('晶体二极管伏安特性曲线', pad=20, fontsize=16)

ax.legend(loc='upper left', fontsize=12)
ax.grid(True, linestyle='--', alpha=0.6)

# ax.text(0.7, 0.9, '正向特性曲线', transform=ax.transAxes, ha='center', fontsize=12, color='red')
# ax.text(0.3, 0.1, '反向特性曲线', transform=ax.transAxes, ha='center', fontsize=12, color='blue')

plt.tight_layout()
plt.show()
