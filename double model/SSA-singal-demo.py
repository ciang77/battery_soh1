import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from scipy.fft import fft

# =========================
# 数据读取
# =========================
def load_data(battery):
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
    counter = 0
    dataset = []

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'discharge':
            data = row['data']
            capacity = data[0][0]['Capacity'][0][0]

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                dataset.append([
                    counter + 1,
                    capacity
                ])
            counter += 1

    df = pd.DataFrame(dataset, columns=['cycle', 'capacity'])
    cap_series = df.groupby('cycle')['capacity'].max()

    soh = cap_series / cap_series.iloc[0]
    soh = soh * 100

    return np.array(soh)


# =========================
# SSA核心函数
# =========================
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

    X = np.column_stack([series[i:i + L] for i in range(K)])

    U, s, VT = np.linalg.svd(X, full_matrices=False)

    components = []
    for i in range(len(s)):
        Xi = s[i] * np.outer(U[:, i], VT[i, :])
        comp = diagonal_averaging(Xi)
        components.append(comp)

    return components, s


# =========================
# 自动分类函数
# =========================
def classify_components(components, singular_values, series):
    # 能量贡献率
    energy = singular_values ** 2
    energy_ratio = energy / np.sum(energy)
    cumulative_energy = np.cumsum(energy_ratio)

    # 自动趋势分量（95%能量）
    trend_rank = np.argmax(cumulative_energy >= 0.95) + 1

    trend = np.sum(components[:trend_rank], axis=0)

    # -------- 频域分类 --------
    def get_freq(signal):
        spec = np.abs(fft(signal))
        return np.argmax(spec[1:])  # 去掉直流

    freqs = [get_freq(c) for c in components]

    periodic = []
    noise = []

    for i in range(trend_rank, len(components)):
        if freqs[i] < 10:
            periodic.append(components[i])
        else:
            noise.append(components[i])

    periodic_sum = np.sum(periodic, axis=0) if periodic else np.zeros_like(series)
    noise_sum = np.sum(noise, axis=0) if noise else np.zeros_like(series)

    return trend, periodic_sum, noise_sum, trend_rank


import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

# 假设 load_data 和 ssa_decompose 已在上方定义
import matplotlib.pyplot as plt

# 假设 load_data 和 ssa_decompose 已在上方定义
import matplotlib.pyplot as plt
import numpy as np

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":

    soh = load_data('B0007')
    window = int(len(soh) / 4)

    components, singular_values = ssa_decompose(soh, window)

    num_show = min(6, len(components))

    # =========================
    # 全局风格（20号字）
    # =========================
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 20
    })

    fig, axes = plt.subplots(
        num_show, 1,
        figsize=(7, 7),
        sharex=True
    )

    if num_show == 1:
        axes = [axes]

    # =========================
    # 统一配色（论文级）
    # =========================
    colors = [
        "#1f4e79",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#7f7f7f"
    ]

    for i, ax in enumerate(axes):

        signal = components[i]

        # =========================
        # 背景块（结构感来源）
        # =========================
        ax.axhspan(
            np.min(signal),
            np.max(signal),
            color=colors[i % len(colors)],
            alpha=0.10
        )

        # =========================
        # 信号线
        # =========================
        ax.plot(
            signal,
            color=colors[i % len(colors)],
            linewidth=2.0
        )

        # =========================
        # ❗去除所有标题/标签
        # =========================
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

    # =========================
    # 外部标签（保留论文必要信息）
    # =========================
    fig.text(
        0.5, 0.02,
        "Cycle",
        ha='center',
        fontsize=20
    )

    fig.text(
        0.02, 0.5,
        "SSA Components",
        va='center',
        rotation='vertical',
        fontsize=20
    )

    # =========================
    # 间距优化（20号字必须加大）
    # =========================
    plt.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.98,
        bottom=0.08,
        hspace=0.40
    )

    # =========================
    # 导出（论文标准）
    # =========================
    plt.savefig(
        "ssa_framework_20pt.svg",
        format="svg",
        bbox_inches="tight",
        transparent=True
    )

    plt.show()

import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":

    soh = load_data('B0007')

    # =========================
    # 全局风格（20号字）
    # =========================
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 20
    })

    fig, ax = plt.subplots(
        1, 1,
        figsize=(7, 2.8)   # 单信号，横向更合理
    )

    # =========================
    # 统一配色（沿用SSA风格）
    # =========================
    color = "#1f4e79"

    # =========================
    # 背景块（与SSA一致的结构风格）
    # =========================
    ax.axhspan(
        np.min(soh),
        np.max(soh),
        color=color,
        alpha=0.10
    )

    # =========================
    # SOH曲线
    # =========================
    ax.plot(
        soh,
        color=color,
        linewidth=2.0
    )

    # =========================
    # 去除坐标刻度与边框
    # =========================
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    # =========================
    # 外部标签
    # =========================
    fig.text(
        0.5, 0.02,
        "Cycle",
        ha='center',
        fontsize=20
    )

    fig.text(
        0.02, 0.5,
        "Raw Signal",
        va='center',
        rotation='vertical',
        fontsize=20
    )

    # =========================
    # 布局优化
    # =========================
    plt.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.95,
        bottom=0.12
    )

    # =========================
    # 导出（论文标准）
    # =========================
    plt.savefig(
        "soh_raw_signal.svg",
        format="svg",
        bbox_inches="tight",
        transparent=True
    )

    plt.show()