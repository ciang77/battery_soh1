import numpy as np
import pandas as pd

import matplotlib.pyplot as plt


def find_maxima(series):
    maxima_indices = []
    for i in range(1, len(series) - 1):
        if series[i] > series[i - 1] and series[i] > series[i + 1]:
            maxima_indices.append(i)
    return maxima_indices

def find_global_maximum(series_list):
    global_max_indices = [maxima[np.argmax(series[maxima])] for series in series_list for maxima in [find_maxima(series)]]
    return global_max_indices

def extract_data_from_global_maximum(series_list, global_max_indices):
    extracted_data = []
    for i, global_max_index in enumerate(global_max_indices):
        extracted_data.append(series_list[i][global_max_index:])
    return extracted_data

# 示例数据
series_list = [
    pd.Series([10, 2, 3, 2, 5, 4, 3, 6, 1, 5, 4]),
    pd.Series([12, 3, 4, 5, 6, 5, 4, 3, 2])
]

# 找到每个Series的极大值点
maxima = [find_maxima(series) for series in series_list]

# 找到每个Series的全局最大值点
global_maxima = find_global_maximum(series_list)

# 提取每个Series中的全局最大值点后面的数据
extracted_data = extract_data_from_global_maximum(series_list, global_maxima)

print("极大值点:", maxima)
print("全局最大值点:", global_maxima)
print("提取的数据:", extracted_data)

plt.figure(figsize=(10, 6))
for i, series in enumerate(series_list):
    plt.plot(series, label=f'Original Series {i+1}', linestyle='--')

# 绘制提取后的数据
for i, series in enumerate(extracted_data):
    plt.plot(series, label=f'Extracted Series {i+1}', linewidth=2)

plt.title('Comparison of Original and Extracted Data')
plt.xlabel('Index')
plt.ylabel('Value')
plt.legend()
plt.show()
