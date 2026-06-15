import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/b7_b5_41.csv')

xiaorong=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/b7_b5_32.csv')
xiaorong=xiaorong.iloc[:, 2]*100

label8=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/act5.csv', header=None)

label8=label8.iloc[:, 0]*100
pre7=nca18_8.iloc[:, 0]*100
single_gru=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/gru.csv')
single_gru=single_gru.iloc[:, 0]*100
gru_da=pd.read_csv('D:/desktop/DA_GATGRU/NASA/nasa75/gru_da1.csv')
gru_da=gru_da.iloc[:, 0]*100


import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import numpy as np  # 仅用于生成测试数据，您实际使用时不需要

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from matplotlib.ticker import MaxNLocator  # <--- 新增：用于控制刻度为整数
import numpy as np

# ==========================================
# 1. 全局样式配置
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
}
rcParams.update(config)

zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=22)


# ==========================================
# 2. 核心绘图函数
# ==========================================
def plot_final_style(data_dict, zoom_range, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- 动态计算标记间隔 ---
    first_key = list(data_dict.keys())[0]
    total_len = len(data_dict[first_key]['data'])
    target_markers = 12
    dynamic_interval = max(1, total_len // target_markers)

    # ==========================================
    # A. 绘制主图
    # ==========================================
    zorder_map = {'Actual': 3, 'DA-GGN': 10}

    for label, props in data_dict.items():
        z_ord = zorder_map.get(label, 5)

        ax.plot(props['data'],
                color=props['color'],
                linestyle='-',
                linewidth=2,
                label=label,
                marker=props['marker'],
                markevery=dynamic_interval,
                markersize=9,
                markerfacecolor='white',
                markeredgewidth=1.5,
                zorder=z_ord)

    # ==========================================
    # B. 主图坐标轴与网格
    # ==========================================
    ax.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')
    ax.set_ylabel('SOH (%)', fontsize=20)
    ax.set_xlabel('Cycle', fontsize=20)
    ax.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    ax.legend(loc='lower left',
              prop={'family': 'Times New Roman', 'size': 16},
              frameon=True,
              facecolor='white',
              edgecolor='black',
              framealpha=1.0,
              handlelength=2)

    # ==========================================
    # C. 绘制插图 (Inset)
    # ==========================================
    axins = inset_axes(ax, width="35%", height="35%", loc='upper right')
    x1, x2, y1, y2 = zoom_range

    for label, props in data_dict.items():
        axins.plot(props['data'],
                   color=props['color'],
                   linestyle='-',
                   linewidth=2)

    # --- 插图坐标轴设置 ---
    axins.set_xlim(x1, x2)
    axins.set_ylim(y1, y2)

    # ★★★ 新增：强制纵轴只显示整数 ★★★
    axins.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

    # 设置插图刻度字体大小
    axins.tick_params(axis='both', which='major', labelsize=14, direction='in')

    # 绘制连接线
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="black", linestyle="--", alpha=0.6)

    plt.tight_layout()

    if save_path:
        import os
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()


# ==========================================
# 3. 数据准备与配置
# ==========================================


data_package = {
    'GGN': {'data': xiaorong, 'color': '#BD7694', 'marker': 's'},
    'GRU': {'data': single_gru, 'color': '#7FABD0', 'marker': 'v'},
    'DA-GRU': {'data': gru_da, 'color': '#B5CD51', 'marker': 'D'},
    'Actual': {'data': label8, 'color': '#EE6F68', 'marker': 'o'},
    'DA-GGN': {'data': pre7, 'color': '#90CCC4', 'marker': '*'},
}

# 局部放大范围
zoom_settings = (60, 90, 80, 90)

plot_final_style(data_package, zoom_settings, save_path='D:/desktop/毕业论文图集/Final_Result_nasa.svg')



def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))

rmse1=get_rmse(label8,xiaorong)
mae1=get_mae(label8,xiaorong)
ape1 = np.abs((label8 -xiaorong) / label8)
mape1 = np.mean(ape1) * 100
from sklearn.metrics import r2_score
r_squared1 = r2_score(label8,xiaorong)

rmse2=get_rmse(label8,single_gru)
mae2=get_mae(label8,single_gru)
ape2 = np.abs((label8 -single_gru) / label8)
mape2 = np.mean(ape2) * 100
from sklearn.metrics import r2_score
r_squared2 = r2_score(label8,single_gru)

rmse3=get_rmse(label8,gru_da)
mae3=get_mae(label8,gru_da)
ape3 = np.abs((label8 -gru_da) / label8)
mape3 = np.mean(ape3) * 100
from sklearn.metrics import r2_score
r_squared3 = r2_score(label8,gru_da)

rmse4=get_rmse(label8,pre7)
mae4=get_mae(label8,pre7)
ape4 = np.abs((label8 -pre7) / label8)
mape4 = np.mean(ape4) * 100
r_squared4 = r2_score(label8,pre7)
from sklearn.metrics import r2_score

# 打印结果
print("Method1:")
print("RMSE:", rmse1)
print("MAE:", mae1)
print("MAPE:", mape1)
print("R2:", r_squared1)

print("\nMethod2:")
print("RMSE:", rmse2)
print("MAE:", mae2)
print("MAPE:", mape2)
print("R2:", r_squared2)

print("\nMethod3:")
print("RMSE:", rmse3)
print("MAE:", mae3)
print("MAPE:", mape3)
print("R2:", r_squared3)

print("\nMethod4:")
print("RMSE:", rmse4)
print("MAE:", mae4)
print("MAPE:", mape4)
print("R2:", r_squared4)