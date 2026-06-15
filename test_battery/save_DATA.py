
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 只显示错误，不显示INFO和WARNING
plt.rcParams['font.family'] = 'Times New Roman'


import os

# 获取当前脚本所在目录
base_dir = os.path.dirname(os.path.abspath(__file__))

# 拼接数据文件的绝对路径
# 训练集ch1  测试集 ch3
csv_path1 = os.path.join(base_dir, 'battery_data', 'ch1.csv')
csv_path3 = os.path.join(base_dir, 'battery_data', 'ch5.csv')

channel1 = pd.read_csv(csv_path1, encoding='gbk')
channel3 = pd.read_csv(csv_path3, encoding='gbk')

# 去掉所有属于最后一个循环编号的行
last_cycle1 = channel1['循环号'].iloc[-1]
channel1 = channel1[channel1['循环号'] != last_cycle1]

last_cycle3 = channel3['循环号'].iloc[-1]
channel3 = channel3[channel3['循环号'] != last_cycle3]


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)


cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)


select_line=[1,4,6,7,8]
cap1=cap1.iloc[:,select_line]
cap3=cap3.iloc[:,select_line]

last_cycle1 = cap1['循环号'].max()
last_cycle_data1 = cap1[cap1['循环号'] == last_cycle1]

last_cycle3 = cap3['循环号'].max()
last_cycle_data3 = cap3[cap3['循环号'] == last_cycle3]

result3 = last_cycle_data3.reset_index()

last_cycle_data3.to_csv('D:/desktop/ch_test.csv', index=False,  encoding='utf-8-sig')

tmp_path = 'data_tmp.csv'
final_path = 'data.csv'

last_cycle_data3.to_csv(tmp_path, index=False, encoding='utf-8-sig')
os.replace(tmp_path, final_path)
