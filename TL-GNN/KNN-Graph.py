import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.spatial import distance

# -----------------------------
# 1. 生成示例数据
# -----------------------------
np.random.seed(42)
X, _ = make_blobs(n_samples=20, centers=3, cluster_std=[0.5, 1.0, 0.3])

# -----------------------------
# 2. 计算每个点的局部密度指标
# -----------------------------
def compute_local_density(X, K0=5):
    n = X.shape[0]
    dists = distance.cdist(X, X)  # pairwise distances
    np.fill_diagonal(dists, np.inf)  # 忽略自身距离
    # 取前 K0 个最近邻平均距离作为密度指标
    density_metric = np.mean(np.sort(dists, axis=1)[:, :K0], axis=1)
    return density_metric

density_metric = compute_local_density(X)

# -----------------------------
# 3. 根据局部密度计算动态K
# -----------------------------
K_min, K_max = 2, 6
d_max, d_min = np.max(density_metric), np.min(density_metric)

dynamic_K = np.round(K_min + (K_max - K_min) * (d_max - density_metric) / (d_max - d_min)).astype(int)

# -----------------------------
# 4. 构建动态KNN图
# -----------------------------
edges = []
for i, K in enumerate(dynamic_K):
    dists = distance.cdist([X[i]], X)[0]
    dists[i] = np.inf  # 忽略自身
    neighbors = np.argsort(dists)[:K]
    for j in neighbors:
        edges.append((i, j))

# -----------------------------
# 5. 绘制原理图
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], s=100, c='skyblue', edgecolors='k')

# 绘制边
for i, j in edges:
    plt.plot([X[i,0], X[j,0]], [X[i,1], X[j,1]], 'gray', alpha=0.6)

# 标注每个节点的动态K
for i, K in enumerate(dynamic_K):
    plt.text(X[i,0], X[i,1]+0.2, f'K={K}', ha='center', fontsize=9, color='red')

plt.title("Dynamic KNN Graph Construction")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.show()
