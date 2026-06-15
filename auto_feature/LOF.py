import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from scipy.interpolate import interp1d
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from scipy.interpolate import CubicSpline

def outlier_fix(data):

    repaired_data = np.copy(data)

    # 对每一列进行异常点检测和修复
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOF 算法进行异常点检测
        lof = LocalOutlierFactor(n_neighbors=20)
        outliers = lof.fit_predict(col_data.reshape(-1, 1))

        # 获取正常数据点
        col_normal = col_data[outliers != -1]
        x_normal = np.arange(len(col_data))[outliers != -1]

        # 对正常数据点建立三次样条插值函数
        spline = CubicSpline(x_normal, col_normal)

        # 对异常点进行修复
        for i, outlier in enumerate(outliers):
            if outlier == -1:
                repaired_data[i, col] = spline(i)

    return repaired_data




# 生成带有异常值的二维数据
np.random.seed(0)
data = np.random.randn(100, 5)
data[10:20, 0] = 10  # 添加异常值

# 调用异常点检测和修复函数
repaired_data = outlier_fix(data)

# 绘制修复前和修复后第一列数据的对比图
plt.figure(figsize=(10, 6))
plt.plot(data[:, 2], 'ro',label='Original Data', )
plt.plot(repaired_data[:, 2], label='Repaired Data', color='green')
plt.xlabel('Index')
plt.ylabel('Value')
plt.title('Comparison of Original and Repaired Data (First Column)')
plt.legend()
plt.grid(True)
plt.show()


print("修复前数据：")
print(data)
print("\n修复后数据：")
print(repaired_data)
