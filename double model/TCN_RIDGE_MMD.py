

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *

SINGLE_ATTENTION_VECTOR = False
def create_dataset(dataset, look_back):
    '''
    Processing the data
    '''
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]

        dataX.append(a)
        dataY.append(dataset[i + look_back, :])
    TrainX = np.array(dataX)
    Train_Y = np.array(dataY)

    return TrainX, Train_Y

def NormalizeMult(data):
    # normalize used for denormalization
    data = np.array(data)
    normalize = np.arange(2 * data.shape[1], dtype='float64')

    normalize = normalize.reshape(data.shape[1], 2)
    print(normalize.shape)
    for i in range(0, data.shape[1]):
        # Column i
        list = data[:, i]
        listlow, listhigh = np.percentile(list, [0, 100])
        # print(i)
        normalize[i, 0] = listlow
        normalize[i, 1] = listhigh
        delta = listhigh - listlow
        if delta != 0:
            # Row j
            for j in range(0, data.shape[0]):
                data[j, i] = (data[j, i] - listlow) / delta
    return data, normalize

def load_data(battery):
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
    counter = 0
    dataset = []
    capacity_data = []

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'discharge':
            ambient_temperature = row['ambient_temperature'][0][0]

            data = row['data']
            capacity = data[0][0]['Capacity'][0][0]

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                voltage_measured = data[0][0]['Voltage_measured'][0][j]
                current_measured = data[0][0]['Current_measured'][0][j]
                temperature_measured = data[0][0]['Temperature_measured'][0][j]
                current_load = data[0][0]['Current_load'][0][j]
                voltage_load = data[0][0]['Voltage_load'][0][j]
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature, capacity,
                                voltage_measured, current_measured,
                                temperature_measured, current_load,
                                voltage_load, Time])

            capacity_data.append([counter + 1, ambient_temperature, capacity])
            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'capacity', 'voltage_measured',
                                       'current_measured', 'temperature_measured',
                                       'current_load', 'voltage_load', 'Time'])

    capacity_data_df = pd.DataFrame(data=capacity_data,
                                    columns=['cycle', 'ambient_temperature',
                                             'capacity'])
    grouped_data = dataset_df.groupby(['cycle'])
    average_data = grouped_data[['voltage_measured', 'capacity', 'current_measured', 'temperature_measured',
                                 'current_load', 'voltage_load', 'Time']].mean().reset_index()

    # 随机保留一行并删除其余重复行
    # dataset_df = dataset_df.sample(frac=1)  # Shuffle the rows
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'])
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    return [dataset_df, capacity_data_df]
from sklearn.preprocessing import MinMaxScaler
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()
B0005, cap5 = load_data('B0005')
B0006, cap6 = load_data('B0006')
B0007, cap7 = load_data('B0007')
selected_columns = [0, 2, 3, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

v7= cvt7[(cvt7['voltage_measured'] > 3.6999) & (cvt7['voltage_measured'] <3.9)]
v5= cvt5[(cvt5['voltage_measured'] >  3.6999) & (cvt5['voltage_measured'] <3.9)]
v6= cvt6[(cvt6['voltage_measured'] >  3.6999) & (cvt6['voltage_measured'] <3.9)]


last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]
last_v6 = v6.groupby('cycle').last().reset_index()
last_vt6 = last_v6.iloc[:, 4]

dyj7 = last_vt7
dyj5 = last_vt5
dyj6 = last_vt6

capacity7=last_v7.iloc[:, 1]
capacity5=last_v5.iloc[:, 1]
capacity6=last_v6.iloc[:, 1]

first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)

pearson_corr7 = dyj7.corr(soh7)
print("等压降时间：", pearson_corr7)

pearson_corr6 = dyj6.corr(soh6)
print("等压降时间：", pearson_corr6)

pearson_corr5 = dyj5.corr(soh5)
print("等压降时间：", pearson_corr6)

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# =========================================================
# 1. SSA
# =========================================================
def diagonal_averaging(X):
    L, K = X.shape
    N = L + K - 1
    y = np.zeros(N)
    counts = np.zeros(N)

    for i in range(L):
        for j in range(K):
            y[i + j] += X[i, j]
            counts[i + j] += 1

    return y / counts


def ssa_decompose(series, window):
    series = np.asarray(series, dtype=float).reshape(-1)
    N = len(series)
    L = window
    K = N - L + 1

    if L < 2 or L > N:
        raise ValueError("window 必须满足 2 <= window <= len(series)")

    X = np.column_stack([series[i:i + L] for i in range(K)])
    U, s, VT = np.linalg.svd(X, full_matrices=False)

    components = []
    for i in range(len(s)):
        Xi = s[i] * np.outer(U[:, i], VT[i, :])
        comp = diagonal_averaging(Xi)
        components.append(comp)

    return components, s


def ssa_split(series, window=42, trend_rank=2):
    components, s = ssa_decompose(series, window)
    trend = np.sum(components[:trend_rank], axis=0)          # 低频
    fluctuation = np.sum(components[trend_rank:], axis=0)    # 高频
    return trend, fluctuation, s, components


# =========================================================
# 2. 滑动窗口构造
# =========================================================
def create_sliding_windows(high_seq, low_seq, label_seq, input_window=24, horizon=1):
    """
    用前 input_window 个点预测第 input_window + horizon - 1 位置的 SOH
    """
    high_seq = np.asarray(high_seq).reshape(-1)
    low_seq = np.asarray(low_seq).reshape(-1)
    label_seq = np.asarray(label_seq).reshape(-1)

    X_high, X_low, Y, indices = [], [], [], []

    N = len(label_seq)
    end = N - input_window - horizon + 1

    for i in range(end):
        X_high.append(high_seq[i:i + input_window])
        X_low.append(low_seq[i:i + input_window])

        y_idx = i + input_window + horizon - 1
        Y.append(label_seq[y_idx])
        indices.append(y_idx)

    return (
        np.array(X_high, dtype=np.float32),
        np.array(X_low, dtype=np.float32),
        np.array(Y, dtype=np.float32).reshape(-1, 1),
        np.array(indices, dtype=np.int64)
    )


def zscore_by_source(src_array, tgt_array, eps=1e-8):
    """
    用源域统计量标准化源域和目标域
    """
    mu = src_array.mean()
    std = src_array.std() + eps
    return (src_array - mu) / std, (tgt_array - mu) / std


# =========================================================
# 3. TCN 高频分支
# =========================================================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) \
            if in_channels != out_channels else None
        self.out_relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.drop1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.drop2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.out_relu(out + res)


class TCNBranch(nn.Module):
    def __init__(self, input_channels=1, num_channels=(32, 64, 64), kernel_size=3, dropout=0.1, feat_dim=64):
        super().__init__()
        layers = []
        for i, out_channels in enumerate(num_channels):
            in_ch = input_channels if i == 0 else num_channels[i - 1]
            dilation = 2 ** i
            layers.append(
                TemporalBlock(
                    in_channels=in_ch,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )
            )
        self.network = nn.Sequential(*layers)
        self.proj = nn.Linear(num_channels[-1], feat_dim)
        self.regressor = nn.Linear(feat_dim, 1)

    def forward(self, x):
        # x: [B, T]
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [B, 1, T]

        h = self.network(x)     # [B, C, T]
        h_last = h[:, :, -1]    # [B, C]
        feat = F.relu(self.proj(h_last))
        pred = self.regressor(feat)
        return feat, pred


# =========================================================
# 4. 分段 Ridge 低频分支
# =========================================================
class PiecewiseRidgeBranch(nn.Module):
    def __init__(self, seq_len=24, num_segments=4):
        super().__init__()
        self.seq_len = seq_len
        self.num_segments = num_segments

        base = seq_len // num_segments
        remainder = seq_len % num_segments
        self.seg_lens = [base + (1 if i < remainder else 0) for i in range(num_segments)]

        self.segment_heads = nn.ModuleList([
            nn.Linear(seg_len, 1) for seg_len in self.seg_lens
        ])

        self.combine = nn.Linear(num_segments, 1)

    def forward(self, x):
        # x: [B, T]
        seg_outputs = []
        start = 0
        for i, seg_len in enumerate(self.seg_lens):
            seg = x[:, start:start + seg_len]
            seg_pred = self.segment_heads[i](seg)
            seg_outputs.append(seg_pred)
            start += seg_len

        seg_outputs = torch.cat(seg_outputs, dim=1)  # [B, num_segments]
        feat = seg_outputs
        pred = self.combine(seg_outputs)
        return feat, pred

    def ridge_penalty(self):
        penalty = 0.0
        for head in self.segment_heads:
            penalty = penalty + torch.sum(head.weight ** 2)
        penalty = penalty + torch.sum(self.combine.weight ** 2)
        return penalty


# =========================================================
# 5. 自适应融合
# =========================================================
class AdaptiveFusion(nn.Module):
    def __init__(self, high_dim, low_dim, hidden_dim=32):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(high_dim + low_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, high_feat, low_feat, high_pred, low_pred):
        fusion_feat = torch.cat([high_feat, low_feat, high_pred, low_pred], dim=1)
        alpha = torch.softmax(self.gate(fusion_feat), dim=1)   # [B, 2]
        final_pred = alpha[:, 0:1] * high_pred + alpha[:, 1:2] * low_pred
        return fusion_feat, final_pred, alpha


# =========================================================
# 6. 总模型
# =========================================================
class TCNPiecewiseRidgeMKMMD(nn.Module):
    def __init__(
        self,
        seq_len=24,
        num_segments=4,
        tcn_channels=(32, 64, 64),
        tcn_kernel_size=3,
        tcn_dropout=0.1,
        high_feat_dim=64
    ):
        super().__init__()
        self.high_branch = TCNBranch(
            input_channels=1,
            num_channels=tcn_channels,
            kernel_size=tcn_kernel_size,
            dropout=tcn_dropout,
            feat_dim=high_feat_dim
        )

        self.low_branch = PiecewiseRidgeBranch(
            seq_len=seq_len,
            num_segments=num_segments
        )

        self.fusion = AdaptiveFusion(
            high_dim=high_feat_dim,
            low_dim=num_segments,
            hidden_dim=32
        )

    def forward(self, x_high, x_low):
        high_feat, high_pred = self.high_branch(x_high)
        low_feat, low_pred = self.low_branch(x_low)

        fusion_feat, final_pred, alpha = self.fusion(
            high_feat, low_feat, high_pred, low_pred
        )

        return {
            "high_feat": high_feat,
            "low_feat": low_feat,
            "fusion_feat": fusion_feat,
            "high_pred": high_pred,
            "low_pred": low_pred,
            "pred": final_pred,
            "alpha": alpha
        }


# =========================================================
# 7. MK-MMD
# =========================================================
def pairwise_squared_distances(x, y):
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    y_norm = (y ** 2).sum(dim=1, keepdim=True).T
    dist = x_norm + y_norm - 2.0 * x @ y.T
    return torch.clamp(dist, min=0.0)


def gaussian_kernel_matrix(x, y, sigmas):
    dist = pairwise_squared_distances(x, y)
    kernels = 0.0
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * sigma ** 2)
        kernels = kernels + torch.exp(-gamma * dist)
    return kernels


def mkmmd_loss(source, target, sigmas=(1, 2, 4, 8, 16)):
    K_ss = gaussian_kernel_matrix(source, source, sigmas)
    K_tt = gaussian_kernel_matrix(target, target, sigmas)
    K_st = gaussian_kernel_matrix(source, target, sigmas)
    return K_ss.mean() + K_tt.mean() - 2.0 * K_st.mean()


def compute_total_loss(
    model,
    src_high,
    src_low,
    y_src,
    tgt_high,
    tgt_low,
    lambda_mmd_high=0.1,
    lambda_mmd_low=0.1,
    lambda_mmd_fusion=0.1,
    lambda_ridge=1e-4,
    sigmas=(1, 2, 4, 8, 16)
):
    src_out = model(src_high, src_low)
    tgt_out = model(tgt_high, tgt_low)

    loss_pred = F.mse_loss(src_out["pred"], y_src)
    loss_mmd_high = mkmmd_loss(src_out["high_feat"], tgt_out["high_feat"], sigmas)
    loss_mmd_low = mkmmd_loss(src_out["low_feat"], tgt_out["low_feat"], sigmas)
    loss_mmd_fusion = mkmmd_loss(src_out["fusion_feat"], tgt_out["fusion_feat"], sigmas)
    loss_ridge = model.low_branch.ridge_penalty()

    total_loss = (
        loss_pred
        + lambda_mmd_high * loss_mmd_high
        + lambda_mmd_low * loss_mmd_low
        + lambda_mmd_fusion * loss_mmd_fusion
        + lambda_ridge * loss_ridge
    )

    loss_dict = {
        "loss_pred": loss_pred.item(),
        "loss_mmd_high": loss_mmd_high.item(),
        "loss_mmd_low": loss_mmd_low.item(),
        "loss_mmd_fusion": loss_mmd_fusion.item(),
        "loss_ridge": loss_ridge.item(),
        "total_loss": total_loss.item()
    }

    return total_loss, loss_dict


# =========================================================
# 8. 评估
# =========================================================
@torch.no_grad()
def predict_model(model, x_high, x_low, device):
    model.eval()
    x_high = torch.tensor(x_high, dtype=torch.float32).to(device)
    x_low = torch.tensor(x_low, dtype=torch.float32).to(device)
    out = model(x_high, x_low)
    pred = out["pred"].detach().cpu().numpy().reshape(-1)
    return pred


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    return mae, rmse, mape


# =========================================================
# 9. 主流程
# =========================================================
if __name__ == "__main__":
    # -----------------------------
    # 这里要求你已经有这4个变量
    # dyj7, soh7, dyj5, soh5
    # 长度应分别对应一致
    # -----------------------------
    dyj7 = np.asarray(dyj7, dtype=float).reshape(-1)
    soh7 = np.asarray(soh7, dtype=float).reshape(-1)

    dyj5 = np.asarray(dyj5, dtype=float).reshape(-1)
    soh5 = np.asarray(soh5, dtype=float).reshape(-1)

    assert len(dyj7) == len(soh7), "dyj7 与 soh7 长度不一致"
    assert len(dyj5) == len(soh5), "dyj5 与 soh5 长度不一致"

    # -----------------------------
    # 参数
    # -----------------------------
    ssa_window = 42
    trend_rank = 2

    input_window = 10   # 不建议直接用168
    horizon = 1
    batch_size = 16
    epochs = 200
    lr = 1e-3

    target_train_ratio = 0.7  # 目标域前70%用于无监督对齐，后30%用于测试

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # -----------------------------
    # 1) 对源域 dyj7 做 SSA
    # -----------------------------
    src_trend, src_fluct, _, _ = ssa_split(
        dyj7,
        window=ssa_window,
        trend_rank=trend_rank
    )

    # -----------------------------
    # 2) 对目标域 dyj5 做 SSA
    # -----------------------------
    tgt_trend, tgt_fluct, _, _ = ssa_split(
        dyj5,
        window=ssa_window,
        trend_rank=trend_rank
    )

    # 高频 / 低频
    src_high = src_fluct
    src_low = src_trend
    tgt_high = tgt_fluct
    tgt_low = tgt_trend

    # -----------------------------
    # 3) 用源域统计量标准化
    # -----------------------------
    src_high, tgt_high = zscore_by_source(src_high, tgt_high)
    src_low, tgt_low = zscore_by_source(src_low, tgt_low)

    # -----------------------------
    # 4) 构造滑动窗口样本
    # -----------------------------
    X_src_high, X_src_low, Y_src, idx_src = create_sliding_windows(
        src_high, src_low, soh7,
        input_window=input_window,
        horizon=horizon
    )

    X_tgt_high, X_tgt_low, Y_tgt, idx_tgt = create_sliding_windows(
        tgt_high, tgt_low, soh5,
        input_window=input_window,
        horizon=horizon
    )

    print("源域窗口样本数:", len(X_src_high))
    print("目标域窗口样本数:", len(X_tgt_high))

    # -----------------------------
    # 5) 目标域按时间顺序划分
    #    前段用于无监督适配，后段用于测试
    # -----------------------------
    split_idx = int(len(X_tgt_high) * target_train_ratio)

    X_tgt_high_train = X_tgt_high[:split_idx]
    X_tgt_low_train = X_tgt_low[:split_idx]

    X_tgt_high_test = X_tgt_high[split_idx:]
    X_tgt_low_test = X_tgt_low[split_idx:]
    Y_tgt_test = Y_tgt[split_idx:]
    idx_tgt_test = idx_tgt[split_idx:]

    # -----------------------------
    # 6) DataLoader
    # -----------------------------
    src_dataset = TensorDataset(
        torch.tensor(X_src_high, dtype=torch.float32),
        torch.tensor(X_src_low, dtype=torch.float32),
        torch.tensor(Y_src, dtype=torch.float32)
    )

    tgt_train_dataset = TensorDataset(
        torch.tensor(X_tgt_high_train, dtype=torch.float32),
        torch.tensor(X_tgt_low_train, dtype=torch.float32)
    )

    src_loader = DataLoader(src_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    tgt_train_loader = DataLoader(tgt_train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # -----------------------------
    # 7) 建模
    # -----------------------------
    model = TCNPiecewiseRidgeMKMMD(
        seq_len=input_window,
        num_segments=4,
        tcn_channels=(32, 64, 64),
        tcn_kernel_size=3,
        tcn_dropout=0.1,
        high_feat_dim=64
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # -----------------------------
    # 8) 训练
    # -----------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        tgt_iter = iter(tgt_train_loader)

        for src_high_batch, src_low_batch, y_src_batch in src_loader:
            try:
                tgt_high_batch, tgt_low_batch = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_train_loader)
                tgt_high_batch, tgt_low_batch = next(tgt_iter)

            src_high_batch = src_high_batch.to(device)
            src_low_batch = src_low_batch.to(device)
            y_src_batch = y_src_batch.to(device)

            tgt_high_batch = tgt_high_batch.to(device)
            tgt_low_batch = tgt_low_batch.to(device)

            optimizer.zero_grad()

            total_loss, loss_dict = compute_total_loss(
                model=model,
                src_high=src_high_batch,
                src_low=src_low_batch,
                y_src=y_src_batch,
                tgt_high=tgt_high_batch,
                tgt_low=tgt_low_batch,
                lambda_mmd_high=0.1,
                lambda_mmd_low=0.1,
                lambda_mmd_fusion=0.1,
                lambda_ridge=1e-4,
                sigmas=(1, 2, 4, 8, 16)
            )

            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch:03d}/{epochs}]  loss={epoch_loss / len(src_loader):.6f}")

    # -----------------------------
    # 9) 在目标域全窗口上预测
    # -----------------------------
    pred_tgt_all = predict_model(model, X_tgt_high, X_tgt_low, device)
    y_tgt_all = Y_tgt.reshape(-1)

    mae, rmse, mape = regression_metrics(y_tgt_all, pred_tgt_all)
    print("\n目标域整体预测结果：")
    print(f"MAE  = {mae:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"MAPE = {mape:.4f}%")

    # -----------------------------
    # 10) 在目标域测试段评估
    # -----------------------------
    pred_tgt_test = predict_model(model, X_tgt_high_test, X_tgt_low_test, device)
    y_tgt_test = Y_tgt_test.reshape(-1)

    mae_test, rmse_test, mape_test = regression_metrics(y_tgt_test, pred_tgt_test)
    print("\n目标域测试段预测结果：")
    print(f"MAE  = {mae_test:.6f}")
    print(f"RMSE = {rmse_test:.6f}")
    print(f"MAPE = {mape_test:.4f}%")

    # -----------------------------
    # 11) 可视化：soh5 真值 vs 预测
    # -----------------------------
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(soh5)), soh5, label="True SOH5", linewidth=2)
    plt.plot(idx_tgt, pred_tgt_all, label="Predicted SOH5", linewidth=2)

    # 标出目标域适配 / 测试分界位置
    if len(idx_tgt_test) > 0:
        plt.axvline(x=idx_tgt_test[0], linestyle="--", label="Target test start")

    plt.xlabel("Cycle index")
    plt.ylabel("SOH")
    plt.title("SOH Prediction on Target Domain (dyj5 -> soh5)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



