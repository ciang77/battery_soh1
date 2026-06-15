import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
import os

# ===========================
# 读取数据
# ===========================
df = pd.read_csv(
    "D:/desktop/history/RES6000/yc_hs_7024.txt",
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
start_date = '2022-10-01'
end_date   = '2023-05-01'

volt_raw = extract_raw_data(df, 'occur_time', 'cur_96', start_date, end_date)
temp_raw = extract_raw_data(df, 'occur_time', 'cur_97', start_date, end_date)
soc_raw  = extract_raw_data(df, 'occur_time', 'cur_98', start_date, end_date)

print(volt_raw.dtype)          # 确认是 float/int
print(temp_raw.head(10))       # 查看前几条数据
print(type(soc_raw.index))



import pandas as pd
from matplotlib.ticker import MaxNLocator

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import rcParams, font_manager
import os

# ==========================================
# 1. 全局样式
# ==========================================
rcParams.update({
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})

zh_font = font_manager.FontProperties(
    fname="C:/Windows/Fonts/simsun.ttc",
    size=20
)

# ==========================================
# 2. SOC 时间序列绘制
# ==========================================
def plot_soc_series(soc_series, save_path=None):

    fig, ax = plt.subplots(figsize=(8, 6))

    # --- SOC 曲线 ---
    ax.plot(
        soc_series.index,
        soc_series.values,
        color='#C44E52',      # 论文级冷蓝
        linewidth=1.8,
        label='SOC'
    )

    # --- 日期刻度自动稀疏 ---
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

    # --- 坐标轴 ---
    ax.set_xlabel('Date', fontsize=20)
    ax.set_ylabel('SOC (%)', fontsize=20)

    # --- 网格 ---
    ax.grid(
        True,
        linestyle='--',
        linewidth=0.8,
        alpha=0.35
    )

    # --- 刻度朝内 ---
    ax.tick_params(
        axis='both',
        direction='in',
        length=5,
        width=1
    )

    # --- 图例 ---
    ax.legend(
        loc='upper left',
        fontsize=18,
        frameon=False,
        edgecolor='black'
    )

    fig.autofmt_xdate(rotation=0)
    plt.tight_layout()

    # --- 保存 ---
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

plot_soc_series(
    soc_raw,
    save_path='D:/desktop/毕业论文图集/dky_soc.svg'
)
