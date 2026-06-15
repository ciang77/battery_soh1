import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphSAGE, knn_graph
from torch_geometric.data import Data

# -----------------------------
# 1. 输入特征
# X: [num_cycles, num_features]
# y: [num_cycles]
# -----------------------------\

import torch
import numpy as np

# 设置随机种子，保证可复现
torch.manual_seed(42)
np.random.seed(42)

# -----------------------------
# 1. 生成虚拟特征
# -----------------------------
num_cycles = 168
num_features = 3

# 假设特征在 0~1 之间随机生成
X = np.random.rand(num_cycles, num_features).astype(np.float32)

# -----------------------------
# 2. 生成虚拟 SOH 标签
# -----------------------------
# 假设 SOH 随循环逐渐下降 + 一些噪声
y = np.linspace(1.0, 0.7, num_cycles) + 0.02 * np.random.randn(num_cycles)
y = np.clip(y, 0.0, 1.0).astype(np.float32)

# 转为 torch 张量
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

print("X shape:", X.shape)  # [168, 4]
print("y shape:", y.shape)  # [168]
print("前5行特征:\n", X[:5])
print("前5个标签:\n", y[:5])
import torch

print("CUDA 可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 设备数量:", torch.cuda.device_count())
    print("当前设备名称:", torch.cuda.get_device_name(0))


X = torch.tensor(X, dtype=torch.float)
y = torch.tensor(y, dtype=torch.float)

# -----------------------------
# 2. 构建动态 KNN 图
# -----------------------------
# k: 邻居数量
k = 5
edge_index = knn_graph(X, k=k, loop=False)  # edge_index: [2, num_edges]

# 创建 PyG 数据对象
data = Data(x=X, edge_index=edge_index, y=y)


# -----------------------------
# 3. 定义 GraphSAGE + GRU 模型
# -----------------------------
class GNN_GRU_SOHPredictor(nn.Module):
    def __init__(self, in_feats, hidden_dim, num_layers=2, gru_hidden=32):
        super().__init__()
        # GraphSAGE
        self.sage = GraphSAGE(in_channels=in_feats, hidden_channels=hidden_dim,
                              num_layers=num_layers)
        # GRU
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=gru_hidden, batch_first=True)
        # 回归输出
        self.fc = nn.Linear(gru_hidden, 1)

    def forward(self, x, edge_index):
        # GraphSAGE 编码
        h = self.sage(x, edge_index)  # [num_cycles, hidden_dim]
        # 加 batch 维度: [1, num_cycles, hidden_dim]
        h_seq = h.unsqueeze(0)
        gru_out, _ = self.gru(h_seq)  # [1, num_cycles, gru_hidden]
        # 取每个时间步的输出
        out = self.fc(gru_out.squeeze(0))  # [num_cycles, 1]
        return out.squeeze(-1)


# -----------------------------
# 4. 初始化模型
# -----------------------------
in_feats = X.shape[1]
hidden_dim = 64
gru_hidden = 32

model = GNN_GRU_SOHPredictor(in_feats, hidden_dim, num_layers=2, gru_hidden=gru_hidden)

# -----------------------------
# 5. 损失函数和优化器
# -----------------------------
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 6. 训练循环
# -----------------------------
epochs = 200
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    pred = model(data.x, data.edge_index)
    loss = criterion(pred, data.y)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# -----------------------------
# 7. 迁移学习示例: 逐层解冻
# -----------------------------
# 假设我们在源域训练好模型，现在微调目标域
# 冻结所有层
for param in model.parameters():
    param.requires_grad = False

# 解冻 GRU 和 fc 层
for param in model.gru.parameters():
    param.requires_grad = True
for param in model.fc.parameters():
    param.requires_grad = True

# 优化器只更新可训练参数
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
