import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams, font_manager

# ==========================================
# 1. 全局字体配置（与前文统一）
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
}
rcParams.update(config)

# 中文字体（用于中文标签）
zh_font = font_manager.FontProperties(
    fname="C:/Windows/Fonts/simsun.ttc",
    size=20
)

# ==========================================
# 2. 数据
# ==========================================
mae3 = [0.0053, 0.0037, 0.0168, 0.0089, 0.0134, 0.0124, 0.0076]
mae4 = [0.0062, 0.0048, 0.0171, 0.0104, 0.0139, 0.0133, 0.0089]
mae5 = [0.0061, 0.0043, 0.0191, 0.0101, 0.0153, 0.0143, 0.0089]

labels = ['0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']
x = np.arange(len(labels))

# 统一高对比度配色
custom_colors = ['#E64B35', '#4DBBD5', '#00A087']
custom_markers = ['s', 'o', '^']

# ==========================================
# 3. 绘图
# ==========================================
plt.figure(figsize=(8, 6))

plt.plot(x, mae3,
         color=custom_colors[0],
         marker=custom_markers[0],
         label='MAE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

plt.plot(x, mae4,
         color=custom_colors[1],
         marker=custom_markers[1],
         label='RMSE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

plt.plot(x, mae5,
         color=custom_colors[2],
         marker=custom_markers[2],
         label='MAPE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

# ==========================================
# 4. 坐标轴与美化
# ==========================================
plt.xlabel(r'$\alpha$', fontsize=20)  # 使用数学符号
plt.ylabel('Metrics', fontsize=20)

plt.xticks(x, labels)
plt.tick_params(axis='both', which='major',
                direction='in',
                width=1,
                length=5)

plt.grid(True, which='major',
         linestyle='--',
         alpha=0.4,
         color='#808080')

plt.legend(loc='upper left',
           fontsize=16,
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
plt.savefig('D:/desktop/毕业论文图集/NCA_chaocanshu.svg', dpi=300, bbox_inches='tight')
plt.show()


rmse3 = [0.0152,	0.0491	,0.0373	,0.0173,	0.0085,	0.0252	,0.0082]
rmse4 = [0.0188	,0.0519,	0.0434,	0.0237,	0.0120	,0.0304	,0.0109]
rmse5 = [0.0181,	0.0573,	0.0425,	0.0192,	0.0102,	0.0283,	0.0099]


plt.figure(figsize=(8, 6))

plt.plot(x, rmse3,
         color=custom_colors[0],
         marker=custom_markers[0],
         label='MAE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

plt.plot(x, rmse4,
         color=custom_colors[1],
         marker=custom_markers[1],
         label='RMSE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

plt.plot(x, rmse5,
         color=custom_colors[2],
         marker=custom_markers[2],
         label='MAPE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

# ==========================================
# 4. 坐标轴与美化
# ==========================================
plt.xlabel(r'$\alpha$', fontsize=20)  # 使用数学符号
plt.ylabel('Metrics', fontsize=20)

plt.xticks(x, labels)
plt.tick_params(axis='both', which='major',
                direction='in',
                width=1,
                length=5)

plt.grid(True, which='major',
         linestyle='--',
         alpha=0.4,
         color='#808080')

plt.legend(loc='upper right',
           fontsize=16,
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
plt.savefig('D:/desktop/毕业论文图集/NASA_chaocanshu.svg', dpi=300, bbox_inches='tight')
plt.show()




mape_3 = [0.0215,	0.0061,	0.0178	,0.0339	,0.0169,	0.0329,	0.0232]
mape_4 = [0.0272,	0.0070,	0.0193,	0.0354	,0.0181	,0.0420	,0.0286]
mape_5 = [0.0232	,0.0068,	0.0205,	0.0377	,0.0194	,0.0354	,0.0250]

plt.figure(figsize=(8, 6))

plt.plot(x, mape_3,
         color=custom_colors[0],
         marker=custom_markers[0],
         label='MAE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

plt.plot(x, mape_4,
         color=custom_colors[1],
         marker=custom_markers[1],
         label='RMSE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

plt.plot(x, mape_5,
         color=custom_colors[2],
         marker=custom_markers[2],
         label='MAPE',
         linewidth=2,
         markersize=8,
         markerfacecolor='white',
         markeredgewidth=1.5)

# ==========================================
# 4. 坐标轴与美化
# ==========================================
plt.xlabel(r'$\alpha$', fontsize=20)  # 使用数学符号
plt.ylabel('Metrics', fontsize=20)

plt.xticks(x, labels)
plt.tick_params(axis='both', which='major',
                direction='in',
                width=1,
                length=5)

plt.grid(True, which='major',
         linestyle='--',
         alpha=0.4,
         color='#808080')

plt.legend(loc='upper left',
           fontsize=16,
           frameon=True,
           facecolor='white',
           framealpha=1.0,
           edgecolor='black',
           handlelength=2)

plt.tight_layout()
plt.savefig('D:/desktop/毕业论文图集/NEWARE_chaocanshu.svg', dpi=300, bbox_inches='tight')
plt.show()