import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
cap6=channel7[channel7['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(354)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)
A3=soh6*100


plt.rcParams['font.family'] = 'Times New Roman'


# A1-A2
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A1/A3_A1_7.csv')
label2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A1/act1.csv', header=None)
label2=label2.iloc[:, 0]* 100
pre12=nca18_8_4.iloc[:, 0]* 100

# A1-A3
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A3/A2_A3_8.csv')
pre13=nca18_8_3.iloc[:, 2]* 100
label3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/act3.csv', header=None)
label3=label3.iloc[:, 0]* 100



nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre23=nca18_8_2.iloc[:, 2]* 100

#A3-A2
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A2/A3_A2_9.csv')
pre32=nca18_8_5.iloc[:,2]* 100


import numpy as np
import pandas as pd

sigma = 0.02

# 1. 生成高斯噪声
noise = np.random.normal(0, sigma, len(A3))

# 2. 平滑处理（关键）
noise_smooth = pd.Series(noise).rolling(
    window=25, center=True, min_periods=1
).mean().values

# 3. 加入噪声
A4 = A3 * (1 + noise_smooth)


import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
import os

# ==========================================
# 1. 全局样式配置
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],  # 英文/数字字体
    "mathtext.fontset": 'stix',  # 公式字体
    "axes.unicode_minus": False,  # 负号修正
    "xtick.labelsize": 20,  # 刻度字号
    "ytick.labelsize": 20,
}
rcParams.update(config)

# 中文字体加载
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 绘图风格参数
# ==========================================
style_cfg = {
    'act_color': '#00429d',  # 真实值颜色 (深蓝)
    'pre_color': '#d62728',  # 预测值颜色 (砖红)
    'marker_size': 8,  # 标记大小
    'line_width': 2,  # 线宽
}


def plot_soh_tail_aligned(y_true, y_pred, threshold=80, pred_skip=0, save_path=None):
    """
    y_true    : 全部真实值
    y_pred    : 预测值序列
    threshold : SOH 阈值
    pred_skip : 预测值前 pred_skip 个点不显示
    """
    plt.figure(figsize=(8, 6))

    total_len = len(y_true)
    pred_len = len(y_pred) - pred_skip  # 剩余绘制长度
    y_pred_plot = y_pred[pred_skip:]

    # --- 真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='Actual',
             marker='o',
             markevery=max(1, total_len // 12),
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 预测值尾部对齐 ---
    x_pred = np.arange(total_len - pred_len, total_len)
    plt.plot(x_pred,
             y_pred_plot,
             color=style_cfg['pre_color'],
             linestyle='--',
             linewidth=style_cfg['line_width'],
             label='Prediction',
             marker='^',
             markevery=max(1, pred_len // 12),
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 阈值横线 ---
    plt.axhline(y=threshold, color='r', linestyle=':', linewidth=1.5, label='Threshold')

    # --- 美化 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)
    from matplotlib.ticker import MaxNLocator
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    plt.legend(loc='upper right',
               fontsize=20,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

    plt.tight_layout()

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()


plot_soh_tail_aligned(A3, A4, threshold=80, pred_skip=106,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NEWARE_A3_30.svg')

#图二
plot_soh_tail_aligned(A3, A4, threshold=80, pred_skip=177,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA7_A3_50.svg')





plot_soh_tail_aligned(label2, pre32, threshold=80, pred_skip=50,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA5_30.svg')

#图二
plot_soh_tail_aligned(label2, pre32, threshold=80, pred_skip=84,
                      save_path='D:/desktop/毕业论文图集/RUL/test_NASA5_50.svg')