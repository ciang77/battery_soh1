import pandas as pd

import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family'] = 'Times New Roman'
dir_path1 = r'D:/PyCharm/code/py_project/CALCE/CS2_35.csv'  # CSV 文件路径
dir_path2 = r'D:/PyCharm/code/py_project/CALCE/CS2_36.csv'
dir_path3 = r'D:/PyCharm/code/py_project/CALCE/CS2_37.csv'
dir_path4 = r'D:/PyCharm/code/py_project/CALCE/CS2_38.csv'

df1 = pd.read_csv(dir_path1)
df2 = pd.read_csv(dir_path2)
df3 = pd.read_csv(dir_path3)
df4 = pd.read_csv(dir_path4)

soh1=df1["SoH"]
soh2=df2["SoH"]
soh3=df3["SoH"]
soh4=df4["SoH"]


target_labels1 = df1.iloc[:, 2]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)*100

target_labels2 = df2.iloc[:, 2]
first_element2 = target_labels2.iloc[0]
pre_soh2 = (target_labels2 / first_element2)*100

target_labels3 = df3.iloc[:, 2]
first_element3 = target_labels3.iloc[0]
pre_soh3 = (target_labels3 / first_element3)*100

target_labels4 = df4.iloc[:, 2]
first_element4 = target_labels4.iloc[0]
pre_soh4 = (target_labels4 / first_element4)*100



import os
import matplotlib.pyplot as plt

styles = {
    'CS2-35': {
        'color': '#EE6F68',
        'marker': 's',
        'label': 'CS2-35'
    },
    'CS2-36': {
        'color': '#90CCC4',
        'marker': 'o',
        'label': 'CS2-36'
    },
    'CS2-37': {
        'color': '#BD7694',
        'marker': '^',
        'label': 'CS2-37'
    },
    'CS2-38': {
        'color': '#B5CD51',
        'marker': 'D',
        'label': 'CS2-38'
    }
}

common_cfg = {
    'line_width': 2,
    'marker_size': 8,
    'target_markers': 12
}


# ==========================================
# 3. 绘图执行
# ==========================================
def plot_four_curves(data1, data2, data3, data4, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- 辅助函数：计算动态间隔 ---
    def get_interval(data):
        return max(1, len(data) // common_cfg['target_markers'])

    # --- 绘制 CS2-35 ---
    plt.plot(data1,
             color=styles['CS2-35']['color'],
             linestyle='-',
             linewidth=common_cfg['line_width'],
             label=styles['CS2-35']['label'],
             marker=styles['CS2-35']['marker'],
             markevery=get_interval(data1),
             markersize=common_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 绘制 CS2-36 ---
    plt.plot(data2,
             color=styles['CS2-36']['color'],
             linestyle='-',
             linewidth=common_cfg['line_width'],
             label=styles['CS2-36']['label'],
             marker=styles['CS2-36']['marker'],
             markevery=get_interval(data2),
             markersize=common_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 绘制 CS2-37 ---
    plt.plot(data3,
             color=styles['CS2-37']['color'],
             linestyle='-',
             linewidth=common_cfg['line_width'],
             label=styles['CS2-37']['label'],
             marker=styles['CS2-37']['marker'],
             markevery=get_interval(data3),
             markersize=common_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=7)

    # --- 绘制 CS2-38 ---
    plt.plot(data4,
             color=styles['CS2-38']['color'],
             linestyle='-',
             linewidth=common_cfg['line_width'],
             label=styles['CS2-38']['label'],
             marker=styles['CS2-38']['marker'],
             markevery=get_interval(data4),
             markersize=common_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=8)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # 刻度朝内
    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5, labelsize=20)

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


# ==========================================
# 4. 执行调用
# ==========================================
# 请确保 pre_soh1, pre_soh2, pre_soh3, pre_soh4 变量在您的环境中已定义
plot_four_curves(pre_soh1, pre_soh2, pre_soh3, pre_soh4,
                 save_path='D:/desktop/double prediction model/CALCE.svg')