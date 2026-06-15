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

import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":

    soh = load_data('B0007')
    window = int(len(soh) / 4)

    components, singular_values = ssa_decompose(soh, window)

    # =========================
    # 频段划分
    # =========================
    high_freq = np.sum(components[:2], axis=0)
    low_freq = np.sum(components[2:], axis=0)

    # =========================
    # 全局风格
    # =========================
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 20
    })

    # =========================
    # 两组颜色（关键修改点）
    # =========================
    colors_set_1 = ["#1f4e79", "#ff7f0e"]   # 原始配色
    colors_set_2 = ["#d62728", "#17becf"]   # 新复制组（红 + 青）

    # =========================================================
    # 第一组图（原始颜色）
    # =========================================================

    fig1, ax1 = plt.subplots(figsize=(7, 3))

    ax1.axhspan(np.min(high_freq), np.max(high_freq),
                color=colors_set_1[0], alpha=0.10)
    ax1.plot(high_freq, color=colors_set_1[0], linewidth=2.0)

    ax1.set_xticks([])
    ax1.set_yticks([])
    for spine in ax1.spines.values():
        spine.set_visible(False)

    plt.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.12)
    plt.savefig("high_frequency_A.svg", bbox_inches="tight", transparent=True)
    plt.show()

    fig2, ax2 = plt.subplots(figsize=(7, 3))

    ax2.axhspan(np.min(low_freq), np.max(low_freq),
                color=colors_set_1[1], alpha=0.10)
    ax2.plot(low_freq, color=colors_set_1[1], linewidth=2.0)

    ax2.set_xticks([])
    ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_visible(False)

    plt.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.12)
    plt.savefig("low_frequency_A.svg", bbox_inches="tight", transparent=True)
    plt.show()

    # =========================================================
    # 第二组图（仅改颜色）
    # =========================================================

    fig3, ax3 = plt.subplots(figsize=(7, 3))

    ax3.axhspan(np.min(high_freq), np.max(high_freq),
                color=colors_set_2[0], alpha=0.10)
    ax3.plot(high_freq, color=colors_set_2[0], linewidth=2.0)

    ax3.set_xticks([])
    ax3.set_yticks([])
    for spine in ax3.spines.values():
        spine.set_visible(False)

    plt.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.12)
    plt.savefig("high_frequency_B.svg", bbox_inches="tight", transparent=True)
    plt.show()

    fig4, ax4 = plt.subplots(figsize=(7, 3))

    ax4.axhspan(np.min(low_freq), np.max(low_freq),
                color=colors_set_2[1], alpha=0.10)
    ax4.plot(low_freq, color=colors_set_2[1], linewidth=2.0)

    ax4.set_xticks([])
    ax4.set_yticks([])
    for spine in ax4.spines.values():
        spine.set_visible(False)

    plt.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.12)
    plt.savefig("low_frequency_B.svg", bbox_inches="tight", transparent=True)
    plt.show()