import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ======================
# 全局风格（Nature / IEEE）
# ======================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ======================
# 路径
# ======================
folder_path = r'D:\desktop\double prediction model\对比实验\CALCE'

# ======================
# 真实值
# ======================
y_true = pd.read_csv(os.path.join(folder_path, 'soh35.csv')).values.flatten()

# ======================
# 预测值
# ======================
preds = {
    "Model-1": pd.read_csv(os.path.join(folder_path, 'pre51.csv')).values.flatten(),
    "Model-2": pd.read_csv(os.path.join(folder_path, 'pre52.csv')).values.flatten(),
    "Model-3": pd.read_csv(os.path.join(folder_path, 'pre56.csv')).values.flatten()
}

# ======================
# Nature风格配色
# ======================
colors = {
    "Model-1": "#1f77b4",
    "Model-2": "#ff7f0e",
    "Model-3": "#2ca02c"
}

# ======================
# 统一坐标范围
# ======================
all_vals = np.concatenate([y_true] + list(preds.values()))
min_v, max_v = all_vals.min(), all_vals.max()

# ======================
# 逐模型绘图
# ======================
for name, y_pred in preds.items():

    plt.figure(figsize=(8, 6))

    x = y_true
    y = y_pred

    # ======================
    # HEXBIN（密度）
    # ======================
    plt.hexbin(
        x, y,
        gridsize=30,
        cmap='Blues',
        mincnt=1,
        alpha=0.7
    )

    # ======================
    # scatter（真实点）
    # ======================
    plt.scatter(
        x, y,
        s=14,
        color=colors[name],
        alpha=0.4,
        edgecolors='none'
    )

    # ======================
    # y = x reference line
    # ======================
    plt.plot(
        [min_v, max_v],
        [min_v, max_v],
        'k--',
        linewidth=2.2
    )

    # ======================
    # 坐标范围 + 等比例
    # ======================
    plt.xlim(min_v, max_v)
    plt.ylim(min_v, max_v)
    plt.gca().set_aspect('equal', adjustable='box')

    # ======================
    # 标签
    # ======================
    plt.xlabel('True Value', fontsize=20)
    plt.ylabel('Estimated Value', fontsize=20)

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # ======================
    # 网格（轻量SCI风格）
    # ======================
    plt.grid(True, linestyle=':', linewidth=0.8, alpha=0.25)

    # ======================
    # 布局优化（防止裁剪）
    # ======================
    plt.tight_layout()
    plt.savefig(f"{name}_CALCE.svg", format='svg', bbox_inches='tight')
    plt.show()