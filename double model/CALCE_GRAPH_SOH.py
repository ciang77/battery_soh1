import pandas as pd

import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family'] = 'Times New Roman'
dir_path1 = r'D:\PyCharm\code\py_project\double model\pre35.csv'  # CSV 文件路径
dir_path2 = r'D:\PyCharm\code\py_project\double model\pre36.csv'
dir_path3 = r'D:\PyCharm\code\py_project\double model\pre37.csv'
dir_path4 = r'D:\PyCharm\code\py_project\double model\pre38.csv'

dir_path5 = r'D:\PyCharm\code\py_project\double model\soh35.csv'  # CSV 文件路径
dir_path6 = r'D:\PyCharm\code\py_project\double model\soh36.csv'
dir_path7 = r'D:\PyCharm\code\py_project\double model\soh37.csv'
dir_path8 = r'D:\PyCharm\code\py_project\double model\soh38.csv'


df1 = pd.read_csv(dir_path1).values.flatten() * 100
df2 = pd.read_csv(dir_path2).values.flatten() * 100
df3 = pd.read_csv(dir_path3).values.flatten() * 100
df4 = pd.read_csv(dir_path4).values.flatten() * 100

df5 = pd.read_csv(dir_path5).values.flatten() * 100
df6 = pd.read_csv(dir_path6).values.flatten() * 100
df7 = pd.read_csv(dir_path7).values.flatten() * 100
df8 = pd.read_csv(dir_path8).values.flatten() * 100

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'  # 全局字体
plt.rcParams['font.size'] = 20  # 全局字体大小设为20
plt.rcParams['axes.linewidth'] = 1.5  # 坐标轴线宽

x = np.arange(len(df5))  # x轴数据（假设df5是真实SOH数据）
plt.figure(figsize=(8, 6))  # 更符合论文比例
plt.plot(x, df5, label="True", color="black", linewidth=2)
plt.plot(x, df1, label="Estimated", linestyle="--", color="red", linewidth=2)
plt.xlabel("Cycle", fontsize=20)  # x轴标签
plt.ylabel("SOH (%)", fontsize=20)  # y轴标签，带有单位
xticks_positions = np.arange(0, len(df5), step=100)  # 根据数据长度调整步长
plt.xticks(xticks_positions, fontsize=20)
plt.yticks(fontsize=20)  # y轴刻度大小
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)  # 设置网格样式和透明度
plt.legend(fontsize=16, frameon=True, loc='upper right')  # 图例放在右上角，字体加粗
ax = plt.gca()  # 获取当前坐标轴
for spine in ax.spines.values():  # 遍历四个边框
    spine.set_linewidth(1)  # 设置边框线宽
plt.tight_layout()  # 自动调整布局，避免标签重叠
plt.savefig('D:/desktop/double prediction model/calce/calce35.svg', format='svg', dpi=300)
plt.show()

x = np.arange(len(df6))  # x轴数据（假设df5是真实SOH数据）
plt.figure(figsize=(8, 6))  # 更符合论文比例
plt.plot(x, df6, label="True", color="black", linewidth=2)
plt.plot(x, df2, label="Estimated", linestyle="--", color="red", linewidth=2)
plt.xlabel("Cycle", fontsize=20)  # x轴标签
plt.ylabel("SOH (%)", fontsize=20)  # y轴标签，带有单位
xticks_positions = np.arange(0, len(df6), step=100)  # 根据数据长度调整步长
plt.xticks(xticks_positions, fontsize=20)
plt.yticks(fontsize=20)  # y轴刻度大小
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)  # 设置网格样式和透明度
plt.legend(fontsize=16, frameon=True, loc='upper right')  # 图例放在右上角，字体加粗
ax = plt.gca()  # 获取当前坐标轴
for spine in ax.spines.values():  # 遍历四个边框
    spine.set_linewidth(1)  # 设置边框线宽
plt.tight_layout()  # 自动调整布局，避免标签重叠
plt.savefig('D:/desktop/double prediction model/calce/calce36.svg', format='svg', dpi=300)
plt.show()

x = np.arange(len(df7))  # x轴数据（假设df5是真实SOH数据）
plt.figure(figsize=(8, 6))  # 更符合论文比例
plt.plot(x, df7, label="True", color="black", linewidth=2)
plt.plot(x, df3, label="Estimated", linestyle="--", color="red", linewidth=2)
plt.xlabel("Cycle", fontsize=20)  # x轴标签
plt.ylabel("SOH (%)", fontsize=20)  # y轴标签，带有单位
xticks_positions = np.arange(0, len(df7), step=100)  # 根据数据长度调整步长
plt.xticks(xticks_positions, fontsize=20)
plt.yticks(fontsize=20)  # y轴刻度大小
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)  # 设置网格样式和透明度
plt.legend(fontsize=16, frameon=True, loc='upper right')  # 图例放在右上角，字体加粗
ax = plt.gca()  # 获取当前坐标轴
for spine in ax.spines.values():  # 遍历四个边框
    spine.set_linewidth(1)  # 设置边框线宽
plt.tight_layout()  # 自动调整布局，避免标签重叠
plt.savefig('D:/desktop/double prediction model/calce/calce37.svg', format='svg', dpi=300)
plt.show()

x = np.arange(len(df8))  # x轴数据（假设df5是真实SOH数据）
plt.figure(figsize=(8, 6))  # 更符合论文比例
plt.plot(x, df8, label="True", color="black", linewidth=2)
plt.plot(x, df4, label="Estimated", linestyle="--", color="red", linewidth=2)
plt.xlabel("Cycle", fontsize=20)  # x轴标签
plt.ylabel("SOH (%)", fontsize=20)  # y轴标签，带有单位
xticks_positions = np.arange(0, len(df8), step=100)  # 根据数据长度调整步长
plt.xticks(xticks_positions, fontsize=20)
plt.yticks(fontsize=20)  # y轴刻度大小
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)  # 设置网格样式和透明度
plt.legend(fontsize=16, frameon=True, loc='upper right')  # 图例放在右上角，字体加粗
ax = plt.gca()  # 获取当前坐标轴
for spine in ax.spines.values():  # 遍历四个边框
    spine.set_linewidth(1)  # 设置边框线宽
plt.tight_layout()  # 自动调整布局，避免标签重叠
plt.savefig('D:/desktop/double prediction model/calce/calce38.svg', format='svg', dpi=300)
plt.show()