# 导入所需的库
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 创建模拟数据集
np.random.seed(0)
X = np.sort(5 * np.random.rand(100, 1), axis=0)
y = np.sin(X).ravel()

# 添加噪声到目标变量
y += 0.2 * np.random.randn(len(X))

# 划分数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# 定义Gaussian Process kernel
kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))

# 创建Gaussian Process Regressor模型
gp_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=0)

# 拟合模型
gp_model.fit(X_train, y_train)

# 预测
y_pred, sigma = gp_model.predict(X_test, return_std=True)

# 评估模型
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Squared Error: {mse}')
print(f'R-squared: {r2}')

# 可视化预测结果
plt.figure(figsize=(10, 6))
plt.plot(X_test, y_test, color='black', label='Actual')
plt.plot(X_test, y_pred, color='red', label='Predicted')
plt.plot(X, np.sin(X), color='blue', linestyle='--', label='True function')
plt.title('Actual vs. Predicted Values')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()
