import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# 生成示例数据（带有噪声）
np.random.seed(42)
data = np.random.randn(300, 3)

# 创建一个新的矩阵来存储降噪后的数据
denoised_data = np.zeros_like(data)

# 对前三个特征进行降噪处理并可视化
plt.figure(figsize=(12, 6))
for i in range(3):  # 只处理前三列数据
    # 构建随机森林模型
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

    # 在带噪声的数据上训练模型
    rf_model.fit(np.arange(data.shape[0]).reshape(-1, 1), data[:, i])

    # 使用模型进行预测
    denoised_column = rf_model.predict(np.arange(data.shape[0]).reshape(-1, 1))

    # 绘制原始数据和降噪后的数据
    plt.subplot(1, 3, i + 1)
    plt.plot(data[:, i], label='Original Data')
    plt.plot(denoised_column, label='Denoised Data')
    plt.title('Feature {}'.format(i + 1))
    plt.legend()

plt.tight_layout()
plt.show()
