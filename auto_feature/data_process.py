import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

# 假设你有一个包含不同长度子列表的列表 data
data = [[1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7]]


max_length = max(len(sublist) for sublist in data)
aligned_data = np.zeros((len(data), max_length))
for i, sublist in enumerate(data):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

plt.figure(figsize=(8, 6))
for i in range(len(aligned_data)):
    plt.plot(aligned_data[i], label=f'Row {i + 1}')

plt.ylabel('Voltage', fontsize=30)
plt.xlabel('Sampling Point', fontsize=30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.legend(fontsize=20)
plt.tight_layout()
plt.show()

data4=data