import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager

# ==========================================
# 1. 全局样式
# ==========================================
config = {
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
}
rcParams.update(config)

zh_font = font_manager.FontProperties(
    fname="C:/Windows/Fonts/simsun.ttc",
    size=18
)

# ==========================================
# 2. 配色与风格
# ==========================================
styles = {
    "voltage": {
        "color": "#1f77b4",   # 蓝色
        "marker": "s",
        "label": "Voltage"
    },
    "current": {
        "color": "#d62728",   # 红色
        "marker": "o",
        "label": "Current"
    }
}

common_cfg = {
    "line_width": 2.5,
    "marker_size": 7,
    "target_markers": 14

}


def get_interval(data):
    return max(1, len(data) // common_cfg["target_markers"])


def save_figure(save_path):
    directory = os.path.dirname(save_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Image saved to: {save_path}")


# ==========================================
# 3. 数据读取
# ==========================================
nasa7_charge = pd.read_csv("D:/desktop/DA_GATGRU/nasa7charge.csv")
nasa7_discharge = pd.read_csv("D:/desktop/DA_GATGRU/nasa7dis.csv")

cycle_charge = nasa7_charge[nasa7_charge["cycle"] == 1]
cycle_discharge = nasa7_discharge[nasa7_discharge["cycle"] == 1]

voltage_charge = cycle_charge.iloc[:, 1]
voltage_discharge = cycle_discharge.iloc[:, 1]
current_charge = cycle_charge.iloc[:, 2]
current_discharge = cycle_discharge.iloc[:, 2]

voltage = pd.concat([voltage_charge, voltage_discharge], ignore_index=True)
current = pd.concat([current_charge, current_discharge], ignore_index=True)

# ==========================================
# 4. 绘图
# ==========================================
fig, ax1 = plt.subplots(figsize=(10, 6))

# --- Voltage ---
line1 = ax1.plot(
    voltage,
    color=styles["voltage"]["color"],
    linestyle="-",
    linewidth=common_cfg["line_width"],
    marker=styles["voltage"]["marker"],
    markersize=common_cfg["marker_size"],
    markevery=get_interval(voltage),
    markerfacecolor="white",
    markeredgewidth=1.5,
    label=styles["voltage"]["label"],
    zorder=5
)

ax1.set_xlabel("Sampling Points", fontsize=20, color="black")
ax1.set_ylabel("Voltage (V)", fontsize=20, color="black")
ax1.tick_params(axis="x", which="major", direction="in", width=1, length=5, colors="black")
ax1.tick_params(axis="y", which="major", direction="in", width=1, length=5, colors="black")

# --- Current ---
ax2 = ax1.twinx()

line2 = ax2.plot(
    current,
    color=styles["current"]["color"],
    linestyle="-",
    linewidth=common_cfg["line_width"],
    marker=styles["current"]["marker"],
    markersize=common_cfg["marker_size"],
    markevery=get_interval(current),
    markerfacecolor="white",
    markeredgewidth=1.5,
    label=styles["current"]["label"],
    zorder=6
)

ax2.set_ylabel("Current (A)", fontsize=20, color="black")
ax2.tick_params(axis="y", which="major", direction="in", width=1, length=5, colors="black")

# ==========================================
# 5. 网格、边框与范围
# ==========================================
ax1.grid(True, which="major", linestyle="--", alpha=0.35, color="#808080")

for spine in ax1.spines.values():
    spine.set_linewidth(1.0)
    spine.set_color("black")

for spine in ax2.spines.values():
    spine.set_linewidth(1.0)
    spine.set_color("black")

x_margin = len(voltage) * 0.02
ax1.set_xlim(-x_margin, len(voltage) - 1 + x_margin)
ax1.set_ylim(voltage.min() - 0.05, voltage.max() + 0.15)
ax2.set_ylim(current.min() - 0.1, current.max() + 0.2)

# ==========================================
# 6. 合并图例
# ==========================================
lines = line1 + line2
labels = [line.get_label() for line in lines]

ax1.legend(
    lines,
    labels,
    loc="lower center",
    fontsize=18,
    frameon=True,
    facecolor="white",
    framealpha=1.0,
    edgecolor="black",
    ncol=2,
    handlelength=2
)

plt.tight_layout()

# ==========================================
# 7. 保存与显示
# ==========================================
save_figure("D:/desktop/double prediction model/NASA_current_voltage.svg")
plt.show()