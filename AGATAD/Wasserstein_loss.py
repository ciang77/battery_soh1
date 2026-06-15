import torch
import torch.nn as nn
import torch.optim as optim


# 定义一个简单的回归模型
class SimpleRegressor(nn.Module):
    def __init__(self):
        super(SimpleRegressor, self).__init__()
        self.fc = nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)


# 生成一些随机数据
torch.manual_seed(0)
X = torch.randn(500, 10)
y = torch.randn(500, 1)

# 初始化模型和优化器
model = SimpleRegressor()
optimizer = optim.Adam(model.parameters(), lr=0.01)


# 定义Wasserstein距离损失函数
def wasserstein_distance(pred, target):
    pred_sorted, _ = torch.sort(pred, dim=0)
    target_sorted, _ = torch.sort(target, dim=0)
    return torch.mean(torch.abs(pred_sorted - target_sorted))


# 训练模型
num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()

    # 前向传播
    outputs = model(X)

    # 计算损失
    loss = wasserstein_distance(outputs, y)

    # 反向传播和优化
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 1 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

print('Training complete.')

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
plt.plot(y.detach().numpy(), '#EE2928', label='tj15')
plt.plot(outputs.detach().numpy(), '#A55BA4', label='tj16')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()

import torch.nn as nn