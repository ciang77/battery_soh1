import os
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# 设置新罗马字体
plt.rcParams['font.family'] = 'Times New Roman'

# 设置文件夹路径
folder_path = r'D:\desktop\double prediction model\消融实验\CALCE'

# CSV文件名
file_names = ['wo SSA.csv', 'wo TCN.csv', 'wo MK-MMD.csv', 'wo Fusion Weights.csv', 'wo Piecewise Ridge.csv', 'True.csv',
              'pre35.csv']

# 创建空的 DataFrame 列表
data_frames = []

# 读取每个CSV文件并存储到列表中，并将数据乘以 100
for file_name in file_names:
    file_path = os.path.join(folder_path, file_name)
    # 读取数据并乘以 100
    data = pd.read_csv(file_path).iloc[:, 0] * 100  # 假设每个文件只有一列数据
    data_frames.append(data)

# 绘图样式设置：学术规范颜色
styles = {
    'wo SSA': {'color': '#666666', 'marker': None, 'label': 'w/o SSA'},  # 深蓝色
    'wo TCN': {'color': '#EE2C2C', 'marker': None, 'label': 'w/o TCN'},  # 草绿色
    'wo MK-MMD': {'color': '#1874CD', 'marker': None, 'label': 'w/o MK-MMD'},  # 柔和紫色
    'wo Fusion Weights': {'color': '#3CB371', 'marker': None, 'label': 'w/o Fusion Weights'},  # 暗红色
    'wo Piecewise Ridge': {'color': '#BA55D3', 'marker': None, 'label': 'w/o Piecewise Ridge'},  # 中灰色
    'True': {'color': '#00CED1', 'marker': None, 'label': 'True'},  # 明亮橙色
    'pre35': {'color': '#DAA520', 'marker': None, 'label': 'Proposed'}  # 深灰色
}





common_cfg = {
    'line_width': 1.5,  # 统一曲线宽度
    'marker_size': 8,
    'target_markers': 12  # 每条线上期望显示的标记数量
}


# 绘制函数
def plot_lines_with_inset(data_frames, styles, common_cfg, save_path=None):
    plt.figure(figsize=(8, 6))

    # 辅助函数：计算动态间隔
    def get_interval(data):
        return max(1, len(data) // common_cfg['target_markers'])

    # 绘制每一条曲线
    for i, data in enumerate(data_frames):
        key = file_names[i].split('.')[0]  # 获取标签（去掉.csv后缀）
        plt.plot(
            data,
            color=styles[key]['color'],
            linestyle='-',
            linewidth=common_cfg['line_width'],
            label=styles[key]['label'],
            marker=styles[key]['marker'],  # 设置 marker=None 以去除标记
            markevery=None,  # 不显示标记
            markersize=common_cfg['marker_size'],
            zorder=i + 1
        )

    # 设置主图标签和格式
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('Cycle', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
    plt.tick_params(axis='both', which='major', labelsize=20)

    # 获取当前坐标轴
    ax = plt.gca()

    # **确保主图网格可见**：
    ax.grid(True, which='both', linestyle='--', alpha=0.4, color='#808080')  # 启用主图的网格

    # 插图
    # 修改为：
    # 精准控制位置：距离左侧 15%，距离底部 10%
    axins = inset_axes(ax, width="30%", height="30%",
                       loc='lower left',
                       bbox_to_anchor=(0.5, 0.1, 1, 1),
                       bbox_transform=ax.transAxes)

    x1, x2, y1, y2 = 400, 500, 80,88 # 放大区域（根据数据调整）

    # 绘制插图的数据
    for i, data in enumerate(data_frames):
        axins.plot(data[x1:x2], styles[file_names[i].split('.')[0]]['color'], linewidth=2)

    # 设置插图的标签和格式
    axins.set_xlim(x1, x2)
    axins.set_ylim(y1, y2)
    axins.tick_params(axis='both', which='major', labelsize=20)

    # 在主图上标记放大区域
    mark_inset(ax, axins, loc1=2, loc2=1, fc="none")

    # **确保插图的网格可见**：
    axins.grid(True, which='both', linestyle='--', alpha=0.4, color='#808080')  # 插图的网格

    # 美化细节
    plt.tight_layout()

    # 保存图像
    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()


# 调用绘图函数
save_path = r'D:/desktop/double prediction model/消融实验/CALCE/CALCE_soh.svg'
plot_lines_with_inset(data_frames, styles, common_cfg, save_path=save_path)