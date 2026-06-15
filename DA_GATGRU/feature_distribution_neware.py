import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
channel2=pd.read_csv('D:/desktop/lab_data/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
channel4=pd.read_csv('D:/desktop/lab_data/ch4.csv', encoding='gbk')
channel5=pd.read_csv('D:/desktop/lab_data/ch5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab_data/ch6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab_data/ch8.csv', encoding='gbk')


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)


cap6=channel6[channel6['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(392)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)


cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)

selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]
cvt3 = cap6.iloc[:, selected_columns]
cvt4 = cap8.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]
v3= cvt3[(cvt3['电流(A)'] > 0)]
v4= cvt4[ (cvt4['电流(A)'] > 0)]


def time_to_seconds(time_str):
    hours, minutes, seconds = map(int, time_str.split(':'))
    return hours * 3600 + minutes * 60 + seconds

# 获取第三列 (time列)
time_column = v1.iloc[:, 1]
seconds_column = time_column.apply(time_to_seconds)
v1.iloc[:, 1] = seconds_column

time_column2 = v2.iloc[:, 1]
seconds_column2 = time_column2.apply(time_to_seconds)
v2.iloc[:, 1] = seconds_column2

time_column3 = v3.iloc[:, 1]
seconds_column3 = time_column3.apply(time_to_seconds)
v3.iloc[:, 1] = seconds_column3

time_column4 = v4.iloc[:, 1]
seconds_column4 = time_column4.apply(time_to_seconds)
v4.iloc[:, 1] = seconds_column4



last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:,1]

last_v3 = v3.groupby('循环号').last().reset_index()
last_vt3= last_v3.iloc[:,1]

last_v4 = v4.groupby('循环号').last().reset_index()
last_vt4= last_v4.iloc[:,1]

import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt

# dyj 数据列表
dyj_list = [last_vt1, last_vt2, last_vt3]
labels = ['A1', 'A2', 'A3']
custom_colors = ['#6DBD44','#64C9D4', '#EE2928']

plt.figure(figsize=(8, 6))  # 增宽图像，便于论文展示
plt.rcParams['font.family'] = 'Times New Roman'

# 绘制 KDE
for dyj, label, color in zip(dyj_list, labels, custom_colors):
    sns.kdeplot(dyj, label=label, fill=True, alpha=0.4, linewidth=2, color=color, common_norm=False)

# 坐标轴和字体设置
plt.xlabel('Feature Value', fontsize=20)
plt.ylabel('Density', fontsize=20)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

# 添加网格，更清晰
plt.grid(True, linestyle='--', alpha=0.3)

# 图例设置
plt.legend(loc='upper right', fontsize=14, framealpha=0.5)

plt.tight_layout()
plt.savefig('D:/desktop/midu_neware_dyj.svg', dpi=300, bbox_inches='tight')
plt.show()