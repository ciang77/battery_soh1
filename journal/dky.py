from typing import Optional

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
import os

# ===========================
# 读取数据
# ===========================
df = pd.read_csv(
    "D:/desktop/history/RES6000/yc_hs_7059.txt",
    sep=",",
    encoding="utf-8"
)

# ===========================
# 函数：提取原始数据指定时间区间
# ===========================
def extract_raw_data(df, time_col, value_col, start_date=None, end_date=None):
    """
    提取指定时间区间内的原始数据（按原始时间采样）
    """
    data = df[[time_col, value_col]].copy()
    data[time_col] = pd.to_datetime(data[time_col])
    data = data.set_index(time_col)

    # 时间区间裁剪
    if start_date:
        data = data.loc[data.index >= pd.to_datetime(start_date)]
    if end_date:
        data = data.loc[data.index <= pd.to_datetime(end_date)]

    return data[value_col]

# ===========================
# 时间区间
# ===========================
start_date = '2021-03-18'
end_date   = '2021-03-21'

volt = extract_raw_data(df, 'occur_time', 'cur_73', start_date, end_date)
temp = extract_raw_data(df, 'occur_time', 'cur_74', start_date, end_date)
soc  = extract_raw_data(df, 'occur_time', 'cur_75', start_date, end_date)

#
# plt.figure(figsize=(12, 6))
# plt.plot(soc, '#A55BA4', label='soc')
# plt.ylabel('SOC', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.tight_layout()
#
# plt.show()
#
# plt.figure(figsize=(12, 6))
# plt.plot(volt, '#A55BA4', label='soc')
# plt.ylabel('VOLT', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.tight_layout()
#
# plt.show()
#
# plt.figure(figsize=(12, 6))
# plt.plot(temp, '#A55BA4', label='soc')
# plt.ylabel('CURR', fontsize=20)
# plt.xlabel('Cycle Number', fontsize=20)
# plt.xticks(fontsize=20)
# plt.yticks(fontsize=20)
# plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
# plt.tick_params(axis='both', which='major', labelsize=20)
# plt.tight_layout()
#
# plt.show()



from sklearn.neighbors import LocalOutlierFactor

def detect_and_repair_daily(
    series,
    n_neighbors=None,
    contamination=0.05,
    param_name='',
    # 平滑强度：越大越“假”，建议 0.15~0.30
    alpha=0.5,
    # 平滑方式：ewm 更自然，span 越大越平滑
    smooth_method="ewm",
    ewm_span=9,
    roll_window=5,
):
    """
    输出：
      series_raw: 原始序列（不改）
      anomaly_series: 异常点（索引+值）
      repaired_series: 修复 + 轻微平滑后的序列（保真版）
    """

    series_raw = series.copy()
    series_clean = series.dropna()
    if len(series_clean) == 0:
        return series_raw, pd.Series([], dtype=float), series_raw

    n_neighbors = n_neighbors or max(2, min(20, len(series_clean)//2))

    # ===== LOF 异常检测 =====
    anomaly_lof = pd.Series([], dtype=float)
    if len(series_clean) >= n_neighbors:
        values = series_clean.values.reshape(-1, 1)
        lof = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination  # 用上你传入的 contamination
        )
        y_pred = lof.fit_predict(values)
        anomaly_lof = series_clean[y_pred == -1]

    # ===== 物理边界异常 =====
    if param_name == 'temp':
        anomaly_phys = series_clean[(series_clean < 25) | (series_clean > 35.0)]
    elif param_name == 'soc':
        anomaly_phys = series_clean[(series_clean < 12) | (series_clean > 92)]
    elif param_name == 'volt':
        anomaly_phys = series_clean[(series_clean < 3.17) | (series_clean > 3.4)]
    else:
        anomaly_phys = pd.Series([], dtype=float)

    # ===== 变化率异常 =====
    diff = series_clean.diff().abs()
    threshold = diff.mean() + 3 * diff.std()
    anomaly_jump = series_clean[diff > threshold]

    # ===== 合并异常 =====
    anomaly_series = pd.concat([anomaly_lof, anomaly_phys, anomaly_jump]).sort_index()
    anomaly_series = anomaly_series[~anomaly_series.index.duplicated(keep='first')]
    anomaly_idx = anomaly_series.index

    # ===== 修复：只改异常点 =====
    repaired = series_clean.copy()
    repaired.loc[anomaly_idx] = pd.NA
    repaired = repaired.interpolate("linear").ffill().bfill()

    # ===== 轻微平滑：得到一个 smooth 版本 =====
    if smooth_method == "ewm":
        smooth = repaired.ewm(span=ewm_span, adjust=False).mean()
    else:
        smooth = repaired.rolling(roll_window, center=True, min_periods=1).mean()

    # ===== 关键：保真融合（防止“太假”）=====
    # 非异常点：原值为主，只吃一点平滑
    # 异常点：用修复/平滑后的值（完全替换）
    repaired_blend = repaired.copy()
    normal_mask = ~repaired_blend.index.isin(anomaly_idx)

    repaired_blend.loc[normal_mask] = (
        (1 - alpha) * series_clean.loc[normal_mask] + alpha * smooth.loc[normal_mask]
    )
    repaired_blend.loc[~normal_mask] = smooth.loc[~normal_mask]

    # ===== 保持物理边界 =====
    if param_name == 'temp':
        repaired_blend = repaired_blend.clip(25, 35.0)
    elif param_name == 'soc':
        repaired_blend = repaired_blend.clip(12, 92)
    elif param_name == 'volt':
        repaired_blend = repaired_blend.clip(3.17, 3.4)

    # 把缺失索引对齐回原始（如果原始有 NaN）
    repaired_full = series_raw.copy()
    repaired_full.loc[repaired_blend.index] = repaired_blend

    return series_raw, anomaly_series, repaired_full

clean_temp, anomaly_temp, repaired_temp = detect_and_repair_daily(
    temp,
    param_name='temp'
)

clean_curr, anomaly_curr, repaired_curr = detect_and_repair_daily(
    soc,
    param_name='soc'
)

clean_volt, anomaly_volt, repaired_volt = detect_and_repair_daily(
    volt,
    param_name='volt'
)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import rcParams, font_manager


# ================================
# 全局样式：Times New Roman
# ================================
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})

# 强制使用 TNR（更稳）
en_font = font_manager.FontProperties(
    fname="C:/Windows/Fonts/times.ttf",  # Windows 默认路径
    size=20
)

colors = {"original": "#6B8FB5", "repaired": "#C44E52"}


# ================================
# 工具函数
# ================================
def _to_series(x, time_index):
    if isinstance(x, pd.Series):
        s = x.copy()
        s.index = time_index
        return s
    return pd.Series(np.asarray(x), index=time_index)


def _format_time_axis(ax, max_ticks=10, date_fmt="%Y-%m"):
    """
    max_ticks: 你希望横轴大概显示多少个刻度（调大就更密，比如 12/16/20）
    """
    locator = mdates.AutoDateLocator(minticks=max(5, max_ticks//2),
                                     maxticks=max_ticks)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))  # 更不挤

    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")
        label.set_fontproperties(en_font)

def _set_tick_font(ax):
    """刻度数字全部设为 Times New Roman"""
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(en_font)
        label.set_fontsize(20)


# ================================
# 主函数：分别绘制原始与修复后
# ================================
def plot_before_after_separate(original,
                               repaired,
                               time_index,
                               ylabel,
                               save_prefix=None,
                               month_interval=2):

    orig = _to_series(original, time_index)
    rep = _to_series(repaired, time_index)

    idx = orig.index.intersection(rep.index)
    orig = orig.loc[idx]
    rep = rep.loc[idx]

    # 统一 y 轴范围（便于对比）
    y_min = np.nanmin([orig.min(), rep.min()])
    y_max = np.nanmax([orig.max(), rep.max()])
    y_pad = 0.08 * (y_max - y_min if y_max > y_min else 1.0)
    y_lim = (y_min - y_pad, y_max + y_pad)

    def draw(series, tag, label_text, color, linestyle, lw):

        fig, ax = plt.subplots(figsize=(12, 8))

        ax.plot(series.index, series.values,
                label=label_text,
                color=color,
                linestyle=linestyle,
                linewidth=lw)

        # ===== Axis labels (English) =====
        ax.set_xlabel("Date", fontproperties=en_font)
        ax.set_ylabel(ylabel, fontproperties=en_font)

        _set_tick_font(ax)

        ax.set_ylim(*y_lim)
        ax.tick_params(direction="in", length=5, width=1)
        ax.grid(True, linestyle="--", alpha=0.3)

        _format_time_axis(ax, max_ticks=6)

        # Legend (English)
        ax.legend(prop=en_font, frameon=False, loc="upper left")

        fig.tight_layout()

        if save_prefix:
            out = f"{save_prefix}_{tag}.svg"
            fig.savefig(out, dpi=600, bbox_inches="tight")
            print("Saved →", out)

        plt.show()

    draw(orig, "orig", "Original data", colors["original"], "-", 1.5)
    draw(rep, "repaired", "Repaired data", colors["repaired"], "--", 1.5)





# ================================
# 调用示例（全部英文）
# ================================
plot_before_after_separate(
    clean_temp,
    repaired_temp,
    time_index=temp.index,
    ylabel="Temperature",
    save_prefix="D:/desktop/temp_clean_dky"
)

plot_before_after_separate(
    clean_curr,
    repaired_curr,
    time_index=soc.index,
    ylabel="SOC (%)",
    save_prefix="D:/desktop/soc_clean_dky"
)

plot_before_after_separate(
    clean_volt,
    repaired_volt,
    time_index=volt.index,
    ylabel="Voltage",
    save_prefix="D:/desktop/volt_clean_dky"
)