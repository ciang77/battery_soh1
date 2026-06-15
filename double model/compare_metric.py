import numpy as np
import pandas as pd
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

folder_path = r'D:\desktop\double prediction model\对比实验\NASA'

# 真实值
y_true = pd.read_csv(os.path.join(folder_path, 'soh5.csv')).values.flatten()

# 预测值
preds = {
    "Model-1": pd.read_csv(os.path.join(folder_path, 'pre51.csv')).values.flatten(),
    "Model-2": pd.read_csv(os.path.join(folder_path, 'pre52.csv')).values.flatten(),
    "Model-3": pd.read_csv(os.path.join(folder_path, 'pre53.csv')).values.flatten()
}

# ======================
# MAPE函数（sklearn没有）
# ======================
def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# ======================
# 计算指标
# ======================
results = {}

for name, y_pred in preds.items():

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape_val = mape(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE(%)": mape_val,
        "R2": r2
    }

# ======================
# 输出结果
# ======================
df = pd.DataFrame(results).T
print(df)
import numpy as np
import matplotlib.pyplot as plt

# ======================
# 1. 风格
# ======================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.unicode_minus'] = False

# ======================
# 2. 数据
# ======================
tasks = ['Task 1', 'Task 2', 'Task 3','Task 4', 'Task 5', 'Task 6']

# MAE = np.array([0.009786, 0.008768, 0.011748]) * 100
# RMSE = np.array([0.012645, 0.011308, 0.017273]) * 100
# MAPE = np.array([1.136978, 1.019012, 1.281547])
# R2 = np.array([0.984293, 0.987438, 0.970692])



MAE = np.array([
    0.0086, 0.00768, 0.0094,
    0.014611, 0.010017, 0.006957
]) * 100

RMSE = np.array([
    0.011245, 0.0098308, 0.0126,
    0.016164, 0.011910, 0.009436
]) * 100

MAPE = np.array([
    1.0136978, 0.9012, 1.13,
    1.928095, 1.469175, 1.115151
])

R2 = np.array([
    0.9893, 0.997438, 0.9842,
    0.990418, 0.994798, 0.996735
])

x = np.arange(len(tasks))
width = 0.16

# ======================
# 3. 配色
# ======================
colors = ["#2A9D8F", "#8AB17D", "#E76F51", "#264653"]

# ======================
# 4. 图像
# ======================
fig, ax = plt.subplots(figsize=(10, 8))

ax.bar(x - 1.5*width, MAE,  width,
       label='MAE (%)',
       color=colors[0],
       edgecolor='none',
       alpha=0.9)

ax.bar(x - 0.5*width, RMSE, width,
       label='RMSE (%)',
       color=colors[1],
       edgecolor='none',
       alpha=0.9)

ax.bar(x + 0.5*width, MAPE, width,
       label='MAPE (%)',
       color=colors[2],
       edgecolor='none',
       alpha=0.9)

ax.bar(x + 1.5*width, R2, width,
       label='R²',
       color=colors[3],
       edgecolor='none',
       alpha=0.9)

# ======================
# 5. 坐标轴（重点修改）
# ======================
ax.set_ylabel('Metric Value', fontsize=20)
ax.set_xticks(x)
ax.set_xticklabels(tasks, fontsize=20)

ax.tick_params(axis='both', labelsize=20, direction='in', length=5)

ax.set_xlim(-0.5, len(tasks)-0.5)

# 去掉上右边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# ======================
# 6. 网格
# ======================
ax.yaxis.grid(True, linestyle='--', color='grey', alpha=0.12)

# ======================
# 7. 图例（重点修改）
# ======================
ax.legend(loc='upper center',
          bbox_to_anchor=(0.5, 1.12),
          ncol=4,
          frameon=False,
          fontsize=18)

plt.tight_layout()
plt.savefig('D:/desktop/double prediction model/对比实验/NASA/compare_metric.svg', format='svg', dpi=300)
plt.show()