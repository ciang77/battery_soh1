import matplotlib.pyplot as plt
import numpy as np

# ======================
# 1. 全局字体
# ======================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ======================
# 2. 数据
# ======================
features = ['H1','H2','H3','H4','H5','H6','H7','H8','H9','H10']
pearson = [-0.9606, 0.9837, 0.9962, 0.9398, -0.7145,
           -0.9858, -0.9352, -0.8097, 0.5863, 0.9974]
mic = [0.9589, 0.9881, 0.9881, 0.9184, 0.7786,
       0.8951, 0.8637, 0.8599, 0.5299, 0.9985]

x = np.arange(len(features))
width = 0.35

# ======================
# 3. 画布
# ======================
fig, ax = plt.subplots(figsize=(8, 6))

# ======================
# 4. 柱状图
# ======================
ax.bar(x - width/2, pearson, width,
       label='PCC',
       color='#2F5D8C',
       edgecolor='black',
       linewidth=0.6,
       zorder=3)

ax.bar(x + width/2, mic, width,
       label='MIC',
       color='#C44E52',
       edgecolor='black',
       linewidth=0.6,
       zorder=3)

# ======================
# 5. 基准线
# ======================
ax.axhline(0, color='black', linewidth=1.0)

ax.set_ylabel('Correlation Coefficient', fontsize=20)
ax.set_xlabel('Health Indicators', fontsize=20)

ax.set_xticks(x)
ax.set_xticklabels(features, fontsize=20)

# ✔ 关键修改：更密集的纵轴刻度
ax.set_yticks(np.arange(-1.0, 1.1, 0.2))
ax.tick_params(axis='y', labelsize=20)

ax.set_ylim(-1.1, 1.2)

# ======================
# 7. tick风格
# ======================
ax.tick_params(axis='x',
               direction='in',
               length=5,
               width=1)

ax.tick_params(axis='y',
               direction='in',
               length=5,
               width=1)

# ======================
# 8. 网格
# ======================
# ======================
# 8. 网格（替换这里）
# ======================
ax.set_axisbelow(True)

ax.yaxis.grid(True, linestyle=':', linewidth=0.8, alpha=0.5)
ax.xaxis.grid(False)


ax.legend(loc='lower right',
          frameon=False,    
          fontsize=18)

plt.tight_layout()

plt.savefig('D:/desktop/double prediction model/nasa/correlation_ieee.svg', format='svg', dpi=300)
plt.show()