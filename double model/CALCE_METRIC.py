import pandas as pd

import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family'] = 'Times New Roman'
dir_path1 = r'D:\PyCharm\code\py_project\double model\pre35.csv'  # CSV 文件路径
dir_path2 = r'D:\PyCharm\code\py_project\double model\pre36.csv'
dir_path3 = r'D:\PyCharm\code\py_project\double model\pre37.csv'
dir_path4 = r'D:\PyCharm\code\py_project\double model\pre38.csv'

dir_path5 = r'D:\PyCharm\code\py_project\double model\soh35.csv'  # CSV 文件路径
dir_path6 = r'D:\PyCharm\code\py_project\double model\soh36.csv'
dir_path7 = r'D:\PyCharm\code\py_project\double model\soh37.csv'
dir_path8 = r'D:\PyCharm\code\py_project\double model\soh38.csv'


df1 = pd.read_csv(dir_path1).values.flatten()
df2 = pd.read_csv(dir_path2).values.flatten()
df3 = pd.read_csv(dir_path3).values.flatten()
df4 = pd.read_csv(dir_path4).values.flatten()

df5 = pd.read_csv(dir_path5).values.flatten()
df6 = pd.read_csv(dir_path6).values.flatten()
df7 = pd.read_csv(dir_path7).values.flatten()
df8 = pd.read_csv(dir_path8).values.flatten()

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error


def calculate_metrics(y_true, y_pred, dataset_name="Dataset"):
    """
    计算并打印四种常用的回归评价指标
    """
    # 1. MAE (平均绝对误差)
    mae = mean_absolute_error(y_true, y_pred)

    # 2. RMSE (均方根误差)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # 3. MAPE (平均绝对百分比误差) - 乘以100转为百分比形式
    try:
        mape = mean_absolute_percentage_error(y_true, y_pred)
    except ValueError:
        mape = np.inf  # 如果y_true包含0值，MAPE无意义
        print(f"Warning: MAPE calculation failed due to zero values in {dataset_name}")

    # 4. R方 (决定系数)
    r2 = r2_score(y_true, y_pred)

    # 打印结果，格式化保留4位小数
    print(f"--- {dataset_name} Evaluation ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAPE : {mape:.4f}%")
    print(f"R²   : {r2:.4f}\n")

    return mae, rmse, mape, r2


# =========================
# 3. 批量计算并输出结果
# =========================
# 将真实值和预测值配对，并放入字典或列表中方便遍历
data_pairs = {
    "Group 1 (df5 vs df1)": (df5, df1),
    "Group 2 (df6 vs df2)": (df6, df2),
    "Group 3 (df7 vs df3)": (df7, df3),
    "Group 4 (df8 vs df4)": (df8, df4)
}

# 遍历计算每组的误差
results = {}
for name, (y_true, y_pred) in data_pairs.items():
    results[name] = calculate_metrics(y_true, y_pred, dataset_name=name)

# 如果你需要将结果保存为DataFrame并导出到CSV，可以加上以下代码：
metrics_df = pd.DataFrame.from_dict(
    results, orient='index', columns=['MAE', 'RMSE', 'MAPE(%)', 'R2']
)
print("汇总表格：\n", metrics_df)

