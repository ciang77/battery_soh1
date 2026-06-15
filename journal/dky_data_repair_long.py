import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
from sklearn.neighbors import LocalOutlierFactor
import os

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
from sklearn.neighbors import LocalOutlierFactor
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
# 日中位数统计函数
# ===========================
def daily_median(df, time_col, value_col):
    """按天计算中位数"""
    data = df[[time_col, value_col]].copy()
    data[time_col] = pd.to_datetime(data[time_col])
    data = data.set_index(time_col)
    median_series = data[value_col].resample('D').median()
    return median_series


def detect_and_repair_daily(series, n_neighbors=None, contamination=0.05, param_name=''):
    """
    异常检测 + 修复
    异常判定：LOF + 物理边界 + 变化率
    """
    series_clean = series.dropna()
    n_neighbors = n_neighbors or max(2, min(20, len(series_clean)//2))

    # LOF 检测
    anomaly_lof = pd.Series([], dtype=float)
    if len(series_clean) >= n_neighbors:
        values = series_clean.values.reshape(-1, 1)
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        y_pred = lof.fit_predict(values)
        anomaly_lof = series_clean[y_pred == -1]

    # 物理边界检测
    if param_name == 'SOC':
        anomaly_phys = series_clean[(series_clean < 0) | (series_clean > 100)]
    elif param_name == '温度':
        anomaly_phys = series_clean[(series_clean < 0) | (series_clean > 60)]
    elif param_name == '电压':
        anomaly_phys = series_clean[(series_clean < 2.5) | (series_clean > 4.3)]
    else:
        anomaly_phys = pd.Series([], dtype=float)

    # 变化率检测（可选，标记连续大跳变）
    diff = series_clean.diff().abs()
    threshold = diff.mean() + 3*diff.std()  # 可调节
    anomaly_jump = series_clean[diff > threshold]

    # 合并异常点
    anomaly_series = pd.concat([anomaly_lof, anomaly_phys, anomaly_jump]).sort_index()
    anomaly_series = anomaly_series[~anomaly_series.index.duplicated(keep='first')]

    # 修复
    repaired_series = series_clean.copy()
    repaired_series[repaired_series.index.isin(anomaly_series.index)] = pd.NA
    repaired_series = repaired_series.ffill().bfill()
    repaired_series = repaired_series.rolling(3, min_periods=1, center=True).mean()

    # 再加一次物理边界限制，保证修复后合法
    if param_name == 'SOC':
        repaired_series = repaired_series.clip(0, 100)
    elif param_name == '温度':
        repaired_series = repaired_series.clip(0, 60)
    elif param_name == '电压':
        repaired_series = repaired_series.clip(2.5, 4.3)

    return series_clean, anomaly_series, repaired_series



config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
}
rcParams.update(config)
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

common_cfg = {'line_width': 2, 'marker_size': 8, 'target_markers': 12}

def plot_original_and_repaired(original_series, repaired_series, anomaly_series=None,
                               ylabel='', xlabel='日期', save_path=None):
    plt.figure(figsize=(12, 6))

    def get_interval(data):
        return max(1, len(data) // common_cfg['target_markers'])

    # 科研论文配色方案（对色盲友好）
    colors = {
        'original': '#4C72B0',  # 柔和蓝
        'repaired': '#55A868',  # 灰绿色
        'anomaly': '#C44E52',  # 柔和红
    }

    markers = {
        'original': 'o',
        'repaired': 's',
        'anomaly': 'x',
    }


    # 异常点
    if anomaly_series is not None and len(anomaly_series) > 0:
        plt.scatter(anomaly_series.index, anomaly_series.values,
                    color=colors['anomaly'],
                    marker=markers['anomaly'],
                    s=100,
                    label='异常点',
                    zorder=10)
    # 原始数据
    plt.plot(original_series,
             color=colors['original'],
             linestyle='--',
             linewidth=common_cfg['line_width'],
             label='原始数据',
             marker=markers['original'],
             markevery=get_interval(original_series),
             markersize=common_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             alpha=0.7,
             zorder=3)

    # 修复后数据
    plt.plot(repaired_series,
             color=colors['repaired'],
             linestyle='-',
             linewidth=common_cfg['line_width'] + 0.5,
             label='修复后数据',
             marker=markers['repaired'],
             markevery=get_interval(repaired_series),
             markersize=common_cfg['marker_size'] + 1,
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)



    # 网格、轴标签
    plt.grid(True, which='major', linestyle='--', alpha=0.3, color='#888888')
    plt.xlabel(xlabel, fontproperties=zh_font, fontsize=20)
    plt.ylabel(ylabel, fontproperties=zh_font, fontsize=20)
    # plt.title(title, fontproperties=zh_font, fontsize=22)  # 已去掉标题
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)
    plt.legend(loc='lower center', prop=zh_font, frameon=True, facecolor='white',
               framealpha=1.0, edgecolor='black', handlelength=2.5)
    plt.tight_layout()

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {save_path}")

    plt.show()

start_date = '2022-06-01'
end_date   = '2022-12-31'

# ===========================
# 处理并绘图
# ===========================
for param_name, col_name, ylabel, save_file in [
    ('电压', 'cur_64', '电压 (V)', 'volt_repaired.svg'),
    ('温度', 'cur_65', '温度 (℃)', 'temp_repaired.svg'),
    ('SOC', 'cur_66', 'SOC (%)', 'soc_repaired.svg')
]:
    median_series = daily_median(df, 'occur_time', col_name).loc[start_date:end_date]
    original, anomaly, repaired = detect_and_repair_daily(median_series, param_name=param_name)

    plot_original_and_repaired(original, repaired, anomaly_series=anomaly,
                               ylabel=ylabel,

                               save_path=f'D:/desktop/毕业论文图集/{save_file}')


