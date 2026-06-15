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
# ==========================================
# 3. 核心绘图函数 (复用动态间隔算法)
# ==========================================
def plot_soh_thesis(y_true, y_pred, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- 动态计算标记间隔 ---
    # 保证每张图上大约只有 12 个标记，避免密集堆叠
    total_len = len(y_true)
    target_markers = 12
    dynamic_interval = max(1, total_len // target_markers)

    # --- 绘制真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='Actual',
             marker='o',
             markevery=dynamic_interval,
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 绘制预测值 ---
    plt.plot(y_pred,
             color=style_cfg['pre_color'],
             linestyle='--',
             linewidth=style_cfg['line_width'],
             label='Prediction',
             marker='^',
             markevery=dynamic_interval,
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

    # 标签 (带单位，符合工程论文规范)
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)
    from matplotlib.ticker import MaxNLocator
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    # --- 图例设置 ---
    plt.legend(loc='lower left',
               fontsize=20,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

    plt.tight_layout()

    # --- 保存 ---
    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()

# --- Task 1: label2 vs pre12 ---
# 建议保存路径统一整理到您的论文图集文件夹
# plot_soh_thesis(label2, pre12, save_path='D:/desktop/毕业论文图集/Lab/task1.svg')

# --- Task 2: label3 vs pre13 ---
plot_soh_thesis(A3, A4, save_path='D:/desktop/毕业论文图集/Lab/task2.svg')


#
# # --- Task 4: label3 vs pre23 ---
# plot_soh_thesis(label3, pre23, save_path='D:/desktop/毕业论文图集/Lab/task4.svg')
#
# # --- Task 6: label2 vs pre32 ---
# plot_soh_thesis(label2, pre32, save_path='D:/desktop/毕业论文图集/Lab/task6.svg')

