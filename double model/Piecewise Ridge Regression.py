import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

# -----------------------------
# 1. 生成示例数据
# -----------------------------
np.random.seed(42)
x = np.linspace(0, 30, 300)
y = np.piecewise(
    x,
    [x < 10, (x >= 10) & (x < 20), x >= 20],
    [lambda x: 0.5 * x + np.random.normal(0, 0.5, len(x)),
     lambda x: -0.3 * x + 8 + np.random.normal(0, 0.5, len(x)),
     lambda x: 0.4 * x - 4 + np.random.normal(0, 0.5, len(x))]
)

# 分段点
breakpoints = [10, 20]

# -----------------------------
# 2. 分段 Ridge Regression 拟合
# -----------------------------
segments = [(0, breakpoints[0]), (breakpoints[0], breakpoints[1]), (breakpoints[1], x[-1])]
x_fit = []
y_fit = []

for start, end in segments:
    mask = (x >= start) & (x < end) if end != x[-1] else (x >= start) & (x <= end)
    X_segment = x[mask].reshape(-1, 1)
    y_segment = y[mask]

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_segment, y_segment)
    y_pred = ridge.predict(X_segment)

    x_fit.append(X_segment.flatten())
    y_fit.append(y_pred)

# -----------------------------
# 3. 绘图美化
#
plt.figure(figsize=(8, 6))

# 原始数据散点
plt.scatter(x, y, color='blue', s=30, alpha=0.6, label='Original Data')

# 分段拟合曲线
colors = ['green', 'orange', 'purple']
for i in range(3):
    plt.plot(x_fit[i], y_fit[i], color=colors[i], lw=3,
             label='Piecewise Ridge Fit' if i == 0 else "")

# 分段点虚线
for bp in breakpoints:
    plt.axvline(bp, color='red', linestyle='--', lw=2)

# 标题
plt.title('Piecewise Ridge Regression', fontsize=18, fontname='Times New Roman')

# 去掉横纵轴标签
plt.xlabel('')
plt.ylabel('')

# 图例（统一字体和字号）
from matplotlib.font_manager import FontProperties

font = FontProperties(family='Times New Roman', size=14)
plt.legend(prop=font)

# 坐标轴刻度
plt.xticks(fontsize=18, fontname='Times New Roman')
plt.yticks(fontsize=18, fontname='Times New Roman')

# 网格
plt.grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('D:/desktop/double prediction model/Piecewise Ridge Regression.svg', format='svg', dpi=300)

plt.show()