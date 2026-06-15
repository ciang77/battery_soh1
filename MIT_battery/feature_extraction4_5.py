import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz


df = pd.read_csv('D:/desktop/ch4.csv')
df5 = pd.read_csv('D:/desktop/ch5.csv')
df = df[(df['Cycle_Index'] != 0) & (df['Cycle_Index'] != 796)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]

result = df.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

# 计算SOH
capacity=result.iloc[:, 9]
first_element = capacity.iloc[0]
soh = (capacity / first_element)

capacity5=result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)
'''
plt.plot(soh, label='Actual SoH', color='r')
plt.plot(soh5, label='Actual SoH', color='g')
plt.show()
'''
# 提取特征，最大温度对应的时间
selected_columns = [1,5,6,7,14]

discharge = df[(df['Discharge_Capacity'] >= 0.0001)]
discharge5 = df5[(df5['Discharge_Capacity']>= 0.0001)]
discharge=discharge.iloc[:, selected_columns]
discharge5=discharge5.iloc[:, selected_columns]


max_temp_idx4 = discharge.groupby('Cycle_Index')['Temperature'].idxmax()
f4=discharge.loc[max_temp_idx4].reset_index(drop=True)
max_Temperature=f4.iloc[:, 4]
max_T_t=f4.iloc[:, 0]

max_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmax()
f5=discharge5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 4]
max_T_t5=f5.iloc[:, 0]


first=df.groupby('Cycle_Index').first().reset_index()
first5=df5.groupby('Cycle_Index').first().reset_index()
first_time=first.iloc[:, 2]
first_time5=first5.iloc[:, 2]

maxt4=max_T_t-first_time
maxt5=max_T_t5-first_time5
'''
pearson_corr = max_Temperature.corr(soh)
print(pearson_corr)

plt.plot(maxt4, label='ch4', color='r')
plt.plot(maxt5, label='ch5', color='g')
plt.show()
'''
# 等压降时间
v = discharge[(discharge['Voltage'] > 2.99) & (discharge['Voltage'] < 3.50)]
v5 = discharge5[(discharge5['Voltage'] > 2.99999) & (discharge5['Voltage'] < 3.50)]

first_v=v.groupby('Cycle_Index').first().reset_index()
first_vt=first_v.iloc[:, 1]
first_v5=v5.groupby('Cycle_Index').first().reset_index()
first_vt5=first_v5.iloc[:, 1]

last_v=v.groupby('Cycle_Index').last().reset_index()
last_vt=last_v.iloc[:, 1]
last_v5=v5.groupby('Cycle_Index').last().reset_index()
last_vt5=last_v5.iloc[:, 1]

dyj=last_vt-first_vt
dyj5=last_vt5-first_vt5

'''
plt.plot(dyj, label='ch4', color='r')
plt.plot(dyj5, label='ch5', color='g')
plt.show()
'''

'''
cycle1_tem=discharge.loc[discharge['Cycle_Index'] == 1, 'Temperature']
plt.plot(cycle1_tem, label='ch4', color='r')
plt.show()
'''
# 最低温度对应的时间
min_temp_idx = discharge.groupby('Cycle_Index')['Temperature'].idxmin()
min4=discharge.loc[min_temp_idx].reset_index(drop=True)
min_Temperature=min4.iloc[:, 4]
min_T_t=min4.iloc[:, 0]

fmin=df.groupby('Cycle_Index').first().reset_index()
fmintime=fmin.iloc[:, 2]
mint=min_T_t-fmintime


min_temp_idx5 = discharge5.groupby('Cycle_Index')['Temperature'].idxmin()
min5=discharge5.loc[min_temp_idx5].reset_index(drop=True)
min_Temperature5=min5.iloc[:, 4]
min_T_t5=min5.iloc[:, 0]

fmin5=df5.groupby('Cycle_Index').first().reset_index()
fmintime5=fmin5.iloc[:, 2]
mint5=min_T_t5-fmintime5
'''
plt.plot(mint, label='ch4', color='g')
plt.plot(mint5, label='ch5', color='r')
plt.show()
'''
pearson_corr = mint.corr(soh)
pearson_corr5 = mint5.corr(soh5)
print(pearson_corr)

# 最低温度对应的位置
sc = [0,1,5,6,7,14]
mindis = df[(df['Discharge_Capacity'] >= 0.0001)]
mindis5 = df5[(df5['Discharge_Capacity']>= 0.0001)]

mindis=mindis.iloc[:, sc]
mindis5=mindis5.iloc[:, sc]

min_point_idx = mindis.groupby('Cycle_Index')['Temperature'].idxmin()
min_point=mindis.loc[min_point_idx].reset_index(drop=True)
m_point=min_point.iloc[:, 0]


fpoint=fmin.iloc[:, 1]
minpoint=m_point-fpoint
'''
plt.plot(minpoint, label='ch5', color='r')
plt.show()

pearson_corr1 = minpoint.corr(soh)
print(pearson_corr1)
'''
# 放电过程电压覆盖面积

unique_cycles = mindis['Cycle_Index'].unique()
cycle_areas = []
for cycle_index in unique_cycles:
    # 提取该循环的温度数据
    cycle_data = mindis.loc[mindis['Cycle_Index'] == cycle_index, 'Voltage']
    time_data = mindis.loc[mindis['Cycle_Index'] == cycle_index, 'Test_Time']

    timt_point=np.diff(time_data)
    area = trapz(cycle_data, dx=timt_point)  # 假设数据点之间的间隔为 1
    cycle_areas.append(area)

unique_cycles5 = mindis5['Cycle_Index'].unique()
cycle_areas5 = []
for cycle_index5 in unique_cycles5:
    # 提取该循环的温度数据
    cycle_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Voltage']
    time_data5 = mindis5.loc[mindis5['Cycle_Index'] == cycle_index5, 'Test_Time']

    timt_point5=np.diff(time_data5)
    area5 = trapz(cycle_data5, dx=timt_point5)  # 假设数据点之间的间隔为 1
    cycle_areas5.append(area5)


cycle_areas = pd.Series(cycle_areas)
cycle_areas5 = pd.Series(cycle_areas5)


pearson_corr2 = cycle_areas5.corr(soh5)
print("每个循环的温度曲线覆盖的面积：", pearson_corr2)
'''
a=mindis.loc[mindis['Cycle_Index'] == 1, 'Voltage']
b= mindis.loc[mindis['Cycle_Index'] == 1, 'Test_Time']
c=np.diff(b)
d=trapz(a, dx=c)

plt.plot(cycle_areas, label='ch4', color='r')
plt.plot(cycle_areas5, label='ch5', color='g')
plt.show()
'''
# 等时间间隔温度的上升（700s）
first_rows = discharge.groupby('Cycle_Index').first()
first_rows5 = discharge5.groupby('Cycle_Index').first()
def find_row_after_700sec(group):
    first_row = group.iloc[0]  # 获取第一行
    time_after_700sec = first_row['Test_Time'] + 700  # 计算过了 700 秒后的时间点
    row_after_700sec = group[group['Test_Time'] >= time_after_700sec].head(1)  # 找到时间超过 700 秒的第一行
    return row_after_700sec

# 找到每个 cycle 第一行基础上过了 700 秒的那一行
rows_after_700sec = discharge.groupby('Cycle_Index').apply(find_row_after_700sec)
rows_after_700sec5 = discharge5.groupby('Cycle_Index').apply(find_row_after_700sec)

f_t=first_rows.iloc[:, 3]
f_t5=first_rows5.iloc[:, 3]
l_t=rows_after_700sec.iloc[:, 4]
l_t5=rows_after_700sec5.iloc[:, 4]

f_t.index = range(len(f_t))
f_t5.index = range(len(f_t5))
l_t.index = range(len(l_t))
l_t5.index = range(len(l_t5))

dt=l_t-f_t
dt5=l_t5-f_t5



plt.plot(dt, label='ch4', color='g')
plt.plot(dt5, label='ch5', color='r')
plt.show()

pearson_corr3 = dt.corr(soh)
print("等时间间隔温度变化：", pearson_corr3)
pearson_corr4 = dt5.corr(soh5)
print("等时间间隔温度变化：", pearson_corr4)


