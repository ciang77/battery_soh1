import numpy as np
import matplotlib.pylab as plt
import pandas as pd


def calculate_moving_average(data, window_size):
    # 데이터를 시리즈로 변환
    series = pd.Series(data)

    # 이동 평균 계산
    moving_avg = series.rolling(window=window_size, min_periods=1).mean()

    return moving_avg.tolist()

#xjtu
df = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing3-4/AE+resfa/results_experiment_1.xlsx')
df1 = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing3-4/AE/results_experiment_1.xlsx')
df2 = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing3-4/AE+esfa/results_experiment_1.xlsx')
df3 = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing3-4/AE+sfa/results_experiment_1.xlsx')


# df = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing1-5/AE+resfa/results_experiment_1.xlsx')
# df1 = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing1-5/AE/results_experiment_1.xlsx')
# df2 = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing1-5/AE+esfa/results_experiment_1.xlsx')
# df3 = pd.read_excel('/home/zxqgy/lxl/bearing/xjtu/bearing1-5/AE+sfa/results_experiment_1.xlsx')


#
# label = df.iloc[:, 0]
# x = range(len(df.iloc[:, 0]))
# data = df.iloc[:, 1]
# data1 = df1.iloc[:, 1]
# data2 = df2.iloc[:, 1]
# data3 = df3.iloc[:, 1]
# t = label
# y = calculate_moving_average(data, 50)
# z = calculate_moving_average(data1, 50)
# a = calculate_moving_average(data2, 50)
# b = calculate_moving_average(data3, 50)
#
#
# plt.plot(x, t, 'k', label='True')
# plt.plot(x, y, 'r',  label='AE+resfa')
# plt.plot(x, z, 'b',  label='AE')
# plt.plot(x, a, 'g',  label='AE+esfa')
# plt.plot(x, b, 'y',  label='AE+sfa')
#
# plt.tick_params(axis='y', labelsize=16)
# plt.tick_params(axis='x', labelsize=16)
# plt.legend(loc="lower left", fontsize=16)
#
#
# plt.savefig('/home/zxqgy/lxl/bearing/no_val/bearing1-3/result.png', dpi=200, bbox_inches='tight')
# plt.show()


# df = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-3/AE+resfa/results3-2.xlsx')
# df1 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-3/AE/results2-1.xlsx')
# df2 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-3/AE+esfa/results3-1.xlsx')
# df3 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-3/AE+sfa/results3-1.xlsx')

# df = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-7/AE+resfa/results3-2.xlsx')
# df1 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-7/AE/results2-1.xlsx')
# df2 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-7/AE+esfa/results3-1.xlsx')
# df3 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-7/AE+sfa/results3-1.xlsx')

# df = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-6/AE+resfa/results3-1.xlsx')
# df1 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-6/AE/results2-1.xlsx')
# df2 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-6/AE+esfa/results3-1.xlsx')
# df3 = pd.read_excel('/home/zxqgy/lxl/bearing/no_val/bearing1-6/AE+sfa/results3-1.xlsx')


size = 5
label = df.iloc[:, 0]
x = range(len(df.iloc[:, 0]))
data = df.iloc[:, 1]
data1 = df1.iloc[:, 1]
data2 = df2.iloc[:, 1]
data3 = df3.iloc[:, 1]
t = label
t_list = t.tolist()
y = calculate_moving_average(data, size)
z = calculate_moving_average(data1, size)
a = calculate_moving_average(data2, size)
b = calculate_moving_average(data3, size)

def make_negative_difference(lst, t_list):
    return [-abs(x - t) for x, t in zip(lst, t_list)]

y_diff = make_negative_difference(y, t_list)
z_diff = make_negative_difference(z, t_list)
a_diff = make_negative_difference(a, t_list)
b_diff = make_negative_difference(b, t_list)


plt.rc('font', family='Times New Roman')
plt.plot(x, t_list, 'k', label='Actual RUL')
plt.plot(x, y, 'r',  label='AE+resfa Prediction')
plt.plot(x, z, '#86e6a0',  label='AE Prediction')
plt.plot(x, a, '#76dde3',  label='AE+esfa Prediction')
plt.plot(x, b, '#e4ea99',  label='AE+sfa Prediction')
plt.xlim(0, max(x))
plt.plot(x, y_diff, 'r')
plt.plot(x, z_diff, '#86e6a0')
plt.plot(x, a_diff, '#76dde3')
plt.plot(x, b_diff, '#e4ea99')
# 添加x轴和y轴标签
plt.xlabel('Time(min)', fontsize=16)
plt.ylabel('Percentage RUL & Error', fontsize=16)
plt.fill_between(x, b_diff, 0, where=[b_diff_i < 0 for b_diff_i in b_diff], color='#e4ea99', alpha=0.5,  label='AE+sfa Error')
plt.fill_between(x, a_diff, 0, where=[a_diff_i < 0 for a_diff_i in a_diff], color='#76dde3', alpha=0.5,  label='AE+esfa Error')
plt.fill_between(x, z_diff, 0, where=[z_diff_i < 0 for z_diff_i in z_diff], color='#06bf11', alpha=0.1,  label='AE Error')
plt.fill_between(x, y_diff, 0, where=[y_diff_i < 0 for y_diff_i in y_diff], color='r', alpha=0.5,  label='AE+resfa Error')

plt.tick_params(axis='y', labelsize=16)
plt.tick_params(axis='x', labelsize=16)
# plt.legend(loc="center left", fontsize=13, ncol=2)
plt.legend(loc="center left", fontsize=10, ncol=2, bbox_to_anchor=(0, 0.6))

plt.savefig('/home/zxqgy/lxl/bearing/xjtu/result1.png', dpi=150, bbox_inches='tight')
plt.show()
