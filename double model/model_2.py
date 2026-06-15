import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# =========================================================
# 1. 配置参数 (集中管理超参数与路径)
# =========================================================
class Config:
    DATA_DIR = 'D:/PyCharm/code/py_project/1DCNN-LSTM/'
    VOLTAGE_MIN = 3.6999
    VOLTAGE_MAX = 3.9

    # SSA 参数
    SSA_WINDOW = 42
    TREND_RANK = 2

    # 窗口参数
    INPUT_WINDOW = 16
    HORIZON = 1

    # 训练参数
    BATCH_SIZE = 16
    EPOCHS = 100
    LR = 1e-3
    TARGET_TRAIN_RATIO = 0.7

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 2. 数据加载与特征工程
# =========================================================
def load_battery_data(battery_id: str, data_dir: str) -> pd.DataFrame:
    """加载原始 .mat 文件并提取所需字段，返回完整 DataFrame。"""
    mat_path = os.path.join(data_dir, f'{battery_id}.mat')
    mat = loadmat(mat_path)

    dataset = []
    counter = 1

    cycles = mat[battery_id][0, 0]['cycle'][0]
    for row in cycles:
        if row['type'][0] == 'discharge':
            ambient_temp = row['ambient_temperature'][0][0]
            data = row['data'][0][0]
            capacity = data['Capacity'][0][0]

            # 使用向量化操作提取单次循环的所有数据点以提升解析速度
            length = len(data['Voltage_measured'][0])
            cycle_data = np.column_stack([
                np.full(length, counter),
                np.full(length, ambient_temp),
                np.full(length, capacity),
                data['Voltage_measured'][0],
                data['Current_measured'][0],
                data['Temperature_measured'][0],
                data['Current_load'][0],
                data['Voltage_load'][0],
                data['Time'][0]
            ])
            dataset.extend(cycle_data)
            counter += 1

    columns = ['cycle', 'ambient_temperature', 'capacity', 'voltage_measured',
               'current_measured', 'temperature_measured', 'current_load',
               'voltage_load', 'Time']

    return pd.DataFrame(data=dataset, columns=columns)


def extract_features_and_soh(battery_id: str, cfg: Config):
    """提取等压降时间 (dyj) 和 SOH 真值，消除冗余的变量声明与硬编码。"""
    df = load_battery_data(battery_id, cfg.DATA_DIR)

    # 根据电压区间截取数据
    mask = (df['voltage_measured'] > cfg.VOLTAGE_MIN) & (df['voltage_measured'] < cfg.VOLTAGE_MAX)
    df_filtered = df[mask][['cycle', 'capacity', 'voltage_measured', 'temperature_measured', 'Time']]

    # 获取每个循环中该电压区间的最后一条记录
    last_records = df_filtered.groupby('cycle').last().reset_index()

    # 提取时间作为等压降时间特征，计算 SOH
    dyj = last_records['Time'].values.astype(float)
    capacity = last_records['capacity'].values.astype(float)
    soh = capacity / capacity[0]

    # 计算皮尔逊相关系数
    correlation = np.corrcoef(dyj, soh)[0, 1]
    print(f"Battery {battery_id} 等压降时间与SOH皮尔逊相关系数: {correlation:.4f}")

    return dyj, soh


# =========================================================
# 3. 信号处理与数据集构造 (SSA & 滑动窗口)
# =========================================================
def diagonal_averaging(X):
    L, K = X.shape
    N = L + K - 1
    y, counts = np.zeros(N), np.zeros(N)
    for i in range(L):
        for j in range(K):
            y[i + j] += X[i, j]
            counts[i + j] += 1
    return y / counts


def ssa_split(series, window=42, trend_rank=2):
    """奇异谱分析分解高低频特征"""
    series = np.asarray(series, dtype=float).reshape(-1)
    N = len(series)
    K = N - window + 1

    X = np.column_stack([series[i:i + window] for i in range(K)])
    U, s, VT = np.linalg.svd(X, full_matrices=False)

    components = []
    for i in range(len(s)):
        Xi = s[i] * np.outer(U[:, i], VT[i, :])
        components.append(diagonal_averaging(Xi))

    trend = np.sum(components[:trend_rank], axis=0)  # 低频分量
    fluctuation = np.sum(components[trend_rank:], axis=0)  # 高频分量
    return trend, fluctuation


def zscore_by_source(src_array, tgt_array, eps=1e-8):
    """领域自适应中的标准化约束：严格使用源域统计量"""
    mu, std = src_array.mean(), src_array.std() + eps
    return (src_array - mu) / std, (tgt_array - mu) / std


def create_sliding_windows(high_seq, low_seq, label_seq, window_size=24, horizon=1):
    N = len(label_seq)
    end = N - window_size - horizon + 1

    X_high = np.array([high_seq[i:i + window_size] for i in range(end)], dtype=np.float32)
    X_low = np.array([low_seq[i:i + window_size] for i in range(end)], dtype=np.float32)

    y_indices = np.arange(end) + window_size + horizon - 1
    Y = np.array(label_seq[y_indices], dtype=np.float32).reshape(-1, 1)

    return X_high, X_low, Y, y_indices


# =========================================================
# 4. 网络架构设计 (TCN + Ridge + MK-MMD)
# =========================================================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.out_relu = nn.ReLU()

    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        return self.out_relu(self.net(x) + res)


class TCNBranch(nn.Module):
    def __init__(self, input_channels=1, num_channels=(32, 64, 64), kernel_size=3, dropout=0.1, feat_dim=64):
        super().__init__()
        layers = []
        for i, out_channels in enumerate(num_channels):
            in_ch = input_channels if i == 0 else num_channels[i - 1]
            layers.append(TemporalBlock(in_ch, out_channels, kernel_size, dilation=2 ** i, dropout=dropout))

        self.network = nn.Sequential(*layers)
        self.proj = nn.Linear(num_channels[-1], feat_dim)
        self.regressor = nn.Linear(feat_dim, 1)

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        h_last = self.network(x)[:, :, -1]
        feat = F.relu(self.proj(h_last))
        return feat, self.regressor(feat)


class PiecewiseRidgeBranch(nn.Module):
    def __init__(self, seq_len=24, num_segments=4):
        super().__init__()
        base, remainder = divmod(seq_len, num_segments)
        self.seg_lens = [base + (1 if i < remainder else 0) for i in range(num_segments)]

        self.segment_heads = nn.ModuleList([nn.Linear(length, 1) for length in self.seg_lens])
        self.combine = nn.Linear(num_segments, 1)

    def forward(self, x):
        seg_outputs, start = [], 0
        for i, length in enumerate(self.seg_lens):
            seg_outputs.append(self.segment_heads[i](x[:, start:start + length]))
            start += length

        feat = torch.cat(seg_outputs, dim=1)
        return feat, self.combine(feat)

    def ridge_penalty(self):
        return sum(torch.sum(head.weight ** 2) for head in self.segment_heads) + \
            torch.sum(self.combine.weight ** 2)


class AdaptiveFusion(nn.Module):
    def __init__(self, high_dim, low_dim, hidden_dim=32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(high_dim + low_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, high_feat, low_feat, high_pred, low_pred):
        fusion_feat = torch.cat([high_feat, low_feat, high_pred, low_pred], dim=1)
        alpha = self.gate(fusion_feat)
        final_pred = alpha[:, 0:1] * high_pred + alpha[:, 1:2] * low_pred
        return fusion_feat, final_pred, alpha


class DomainAdaptationModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.high_branch = TCNBranch(feat_dim=64)
        self.low_branch = PiecewiseRidgeBranch(seq_len=cfg.INPUT_WINDOW, num_segments=4)
        self.fusion = AdaptiveFusion(high_dim=64, low_dim=4)

    def forward(self, x_high, x_low):
        high_feat, high_pred = self.high_branch(x_high)
        low_feat, low_pred = self.low_branch(x_low)
        fusion_feat, final_pred, _ = self.fusion(high_feat, low_feat, high_pred, low_pred)

        return {"high_feat": high_feat, "low_feat": low_feat, "fusion_feat": fusion_feat,
                "pred": final_pred}


# =========================================================
# 5. 损失函数与度量 (MK-MMD)
# =========================================================
def mkmmd_loss(source, target, sigmas=(1, 2, 4, 8, 16)):
    def gaussian_kernel(x, y):
        dist = torch.clamp((x ** 2).sum(1, keepdim=True) + (y ** 2).sum(1, keepdim=True).T - 2.0 * x @ y.T, min=0.0)
        return sum(torch.exp(-1.0 / (2.0 * s ** 2) * dist) for s in sigmas)

    return gaussian_kernel(source, source).mean() + gaussian_kernel(target, target).mean() - 2.0 * gaussian_kernel(
        source, target).mean()


def calculate_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    return mae, rmse, mape


# =========================================================
# 6. 主控流程
# =========================================================
def main():
    cfg = Config()

    # 1. 数据预处理
    dyj_src, soh_src = extract_features_and_soh('B0007', cfg)
    dyj_tgt, soh_tgt = extract_features_and_soh('B0005', cfg)

    # 2. 信号分解与规范化
    src_low, src_high = ssa_split(dyj_src, cfg.SSA_WINDOW, cfg.TREND_RANK)
    tgt_low, tgt_high = ssa_split(dyj_tgt, cfg.SSA_WINDOW, cfg.TREND_RANK)

    src_high, tgt_high = zscore_by_source(src_high, tgt_high)
    src_low, tgt_low = zscore_by_source(src_low, tgt_low)

    # 3. 构建张量序列
    X_src_h, X_src_l, Y_src, _ = create_sliding_windows(src_high, src_low, soh_src, cfg.INPUT_WINDOW, cfg.HORIZON)
    X_tgt_h, X_tgt_l, Y_tgt, idx_tgt = create_sliding_windows(tgt_high, tgt_low, soh_tgt, cfg.INPUT_WINDOW, cfg.HORIZON)

    split_idx = int(len(X_tgt_h) * cfg.TARGET_TRAIN_RATIO)

    src_loader = DataLoader(TensorDataset(torch.tensor(X_src_h), torch.tensor(X_src_l), torch.tensor(Y_src)),
                            batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True)
    tgt_loader = DataLoader(TensorDataset(torch.tensor(X_tgt_h[:split_idx]), torch.tensor(X_tgt_l[:split_idx])),
                            batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True)

    # 4. 模型初始化与训练
    model = DomainAdaptationModel(cfg).to(cfg.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR)

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        tgt_iter = iter(tgt_loader)

        for src_h, src_l, y_src in src_loader:
            try:
                tgt_h, tgt_l = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader)  # 先重置迭代器
                tgt_h, tgt_l = next(tgt_iter)  # 再从新迭代器取数据

            src_h, src_l, y_src = src_h.to(cfg.DEVICE), src_l.to(cfg.DEVICE), y_src.to(cfg.DEVICE)
            tgt_h, tgt_l = tgt_h.to(cfg.DEVICE), tgt_l.to(cfg.DEVICE)

            optimizer.zero_grad()
            out_src, out_tgt = model(src_h, src_l), model(tgt_h, tgt_l)

            # 计算总损失 (MSE + MK-MMD + Ridge Penalty)
            loss_pred = F.mse_loss(out_src["pred"], y_src)
            loss_mmd = sum(mkmmd_loss(out_src[k], out_tgt[k]) for k in ["high_feat", "low_feat", "fusion_feat"]) * 0.1
            loss_ridge = model.low_branch.ridge_penalty() * 1e-4

            loss = loss_pred + loss_mmd + loss_ridge
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{cfg.EPOCHS}] Loss = {epoch_loss / len(src_loader):.6f}")

    # 5. 评估与可视化
    model.eval()
    with torch.no_grad():
        out_all = model(torch.tensor(X_tgt_h).to(cfg.DEVICE), torch.tensor(X_tgt_l).to(cfg.DEVICE))
        pred_tgt_all = out_all["pred"].cpu().numpy().reshape(-1)

    mae, rmse, mape = calculate_metrics(Y_tgt[split_idx:], pred_tgt_all[split_idx:])
    print(f"\n目标域测试段评估：MAE={mae:.6f}, RMSE={rmse:.6f}, MAPE={mape:.4f}%")

    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(soh_tgt)), soh_tgt, label="True SOH", linewidth=2)
    plt.plot(idx_tgt, pred_tgt_all, label="Predicted SOH", linewidth=2)
    plt.axvline(x=idx_tgt[split_idx], linestyle="--", color='red', label="Target Test Start")
    plt.xlabel("Cycle Index"), plt.ylabel("SOH"), plt.legend(), plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()