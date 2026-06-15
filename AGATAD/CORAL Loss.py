import torch


def coral_loss(source, target):
    d = source.size(1)

    # Compute the covariance matrices
    source_cov = torch.mm(source.t(), source) / (source.size(0) - 1)
    target_cov = torch.mm(target.t(), target) / (target.size(0) - 1)

    # Compute the Frobenius norm between the covariance matrices
    loss = torch.norm(source_cov - target_cov, p='fro') ** 2

    # Normalize the loss by the dimensionality of the data
    loss = loss / (4 * d * d)

    return loss


# 示例数据
source_features = torch.randn(100, 50)  # 100个样本，每个样本50个特征
target_features = torch.randn(100, 50)  # 100个样本，每个样本50个特征

# 计算CORAL Loss
loss = coral_loss(source_features, target_features)
print(f'CORAL Loss: {loss.item():.4f}')
