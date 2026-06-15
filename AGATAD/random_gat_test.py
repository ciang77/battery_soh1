import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
plt.rc('font', family='Times New Roman')

class GATRegression(nn.Module):
    def __init__(self, in_feats, h_feats, out_feats, num_heads=1, num_layers=2):
        super(GATRegression, self).__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATConv(in_feats, h_feats, heads=num_heads, concat=True))
        for _ in range(1, num_layers - 1):
            self.gat_layers.append(GATConv(h_feats * num_heads, h_feats, heads=num_heads, concat=True))
        self.gat_layers.append(GATConv(h_feats * num_heads, out_feats, heads=1, concat=False))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.gat_layers):
            x, attention_weights = layer(x, edge_index, return_attention_weights=True)
            print(f"Layer {i + 1} attention weights: {attention_weights[1].detach().cpu().numpy()}")
            if i != len(self.gat_layers) - 1:
                x = F.elu(x)
        return x,attention_weights


# Sample data
num_nodes = 70
num_node_features = 2
edge_index = torch.randint(0, num_nodes, (2, 100), dtype=torch.long)
edge_index = to_undirected(edge_index)  # Ensure the graph is undirected

x = torch.randn(num_nodes, num_node_features)  # Node features

# Create the model
model = GATRegression(in_feats=num_node_features, h_feats=16, out_feats=1, num_heads=8, num_layers=3)

# Training setup
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# Dummy target for regression
target = torch.randn(num_nodes, 1)

# Training loop
model.train()
for epoch in range(10):  # Number of epochs
    optimizer.zero_grad()

    # Forward pass
    output,att = model(x, edge_index)

    # Compute loss
    loss = criterion(output, target)
    loss.backward()

    # Update weights
    optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item()}")

attention_weights = att[1]

# 正确的转换步骤
attention_weights_np = attention_weights.detach().cpu().numpy()



weights_2d = np.random.rand(num_nodes, 1)  # 生成示例二维数据

plt.rcParams.update({'font.size': 18})

fig, ax = plt.subplots(figsize=(8, 6))  # 调整图的大小以适应数据

heatmap = ax.imshow(attention_weights_np.T, cmap='jet', aspect='auto', interpolation='nearest')

ax.set_title('Weights Graph')
ax.set_xlabel('Edge')
ax.set_yticks([])  # 去掉 y 轴刻度
ax.set_ylabel('')

cbar = plt.colorbar(heatmap, ax=ax, orientation='vertical', pad=0.02)


tick_interval = 10
plt.ylabel('Attention Weight', fontsize=20)
plt.show()

from torch_geometric.utils import to_undirected

