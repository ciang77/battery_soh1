import torch
import torch.nn as nn
import torch.optim as optim
from geomloss import SamplesLoss


class DomainAdaptationModel(nn.Module):
    def __init__(self):
        super(DomainAdaptationModel, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.classifier = nn.Linear(32, 10)

    def forward(self, x):
        features = self.feature_extractor(x)
        class_preds = self.classifier(features)
        return features, class_preds


# 初始化模型、优化器和OT损失
model = DomainAdaptationModel()
optimizer = optim.Adam(model.parameters(), lr=0.001)
ot_loss_fn = SamplesLoss("sinkhorn", p=2, blur=0.05)

# 假设 source_features 和 target_features 是源域和目标域的特征
source_features = torch.randn(100, 128)
target_features = torch.randn(100, 128)
source_labels = torch.randint(0, 10, (100,))

num_epochs=100

# 训练循环
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()

    # 计算源域特征和分类预测
    source_feats, source_preds = model(source_features)

    # 计算目标域特征
    target_feats, _ = model(target_features)


    # 计算最优传输损失
    ot_loss = ot_loss_fn(source_feats, target_feats)

    # 组合损失
    loss = ot_loss
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item()}")

import numpy as np
