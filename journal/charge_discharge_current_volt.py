

import pandas as pd
import matplotlib.pyplot as plt

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
import os

# ==========================================
# 1. 全局样式
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
}
rcParams.update(config)

zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=18)

# ==========================================
# 2. 配色与风格
# ==========================================
styles = {
    'voltage': {
        'color': '#ff7f0e',   # Orange
        'marker': 'o',
        'label': 'Voltage'
    },
    'current': {
        'color': '#2ca02c',   # Green
        'marker': '^',
        'label': 'Current'
    }
}

common_cfg = {
    'lw': 2,
    'ms': 7,
    'target_markers': 15
}

def get_interval(data):
    return max(1, len(data)//common_cfg['target_markers'])

# ==========================================
# 3. 数据读取
# ==========================================
nasa7ch = pd.read_csv('D:/desktop/DA_GATGRU/nasa7charge.csv')
nasa7dis = pd.read_csv('D:/desktop/DA_GATGRU/nasa7dis.csv')

cycle1ch = nasa7ch[nasa7ch['cycle'] == 1]
cycle1dis = nasa7dis[nasa7dis['cycle'] == 1]

vch = cycle1ch.iloc[:, 1]
vdis = cycle1dis.iloc[:, 1]
cch = cycle1ch.iloc[:, 2]
cdis = cycle1dis.iloc[:, 2]

voltage = pd.concat([vch, vdis], ignore_index=True)
current = pd.concat([cch, cdis], ignore_index=True)

# ==========================================
# 4. 绘图
# ==========================================
fig, ax1 = plt.subplots(figsize=(10,6))

# --- Voltage ---
l1 = ax1.plot(voltage,
        color=styles['voltage']['color'],
        linewidth=common_cfg['lw'],
        marker=styles['voltage']['marker'],
        markersize=common_cfg['ms'],
        markevery=get_interval(voltage),
        markerfacecolor='white',
        markeredgewidth=1.5,
        label=styles['voltage']['label'],
        zorder=5)

ax1.set_xlabel('Sampling Points',  fontsize=20)
ax1.set_ylabel('Voltage',  fontsize=20)
ax1.tick_params(direction='in', length=5)

# --- Current ---
ax2 = ax1.twinx()

l2 = ax2.plot(current,
        color=styles['current']['color'],
        linewidth=common_cfg['lw'],
        marker=styles['current']['marker'],
        markersize=common_cfg['ms'],
        markevery=get_interval(current),
        markerfacecolor='white',
        markeredgewidth=1.5,
        label=styles['current']['label'],
        zorder=6)

ax2.set_ylabel('Current',  fontsize=20)
ax2.tick_params(direction='in', length=5)

# ==========================================
# 5. 网格 + 范围
# ==========================================
ax1.grid(True, linestyle='--', alpha=0.4)

ax1.set_ylim(top=voltage.max()*1.15)
ax2.set_ylim(top=current.max()*1.2)

# ==========================================
# 6. 合并图例（关键）
# ==========================================
lines = l1 + l2
labels = [l.get_label() for l in lines]

ax1.legend(lines, labels,
           loc='lower center',
           fontsize=18,
           frameon=True,
           edgecolor='black',
           ncol=2,
          )

plt.tight_layout()

plt.savefig('D:/desktop/毕业论文图集/NASA_current_voltage.svg', dpi=300, bbox_inches='tight')
plt.show()

