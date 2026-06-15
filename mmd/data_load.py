import statsmodels.api as sm

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import numpy as np

plt.rc('font', family='Times New Roman')

cy15=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#15.csv')
cy16=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#14.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]

result15 = xj15.groupby('cycle number').last().reset_index()
capacity15 = result15.iloc[:, 3]
first_element15 = capacity15.iloc[0]
soh15 = (capacity15 / first_element15)

result16 = xj16.groupby('cycle number').last().reset_index()
capacity16 = result16.iloc[:, 3]
first_element16 = capacity16.iloc[0]
soh16 = (capacity16 / first_element16)

result18 = xj18.groupby('cycle number').last().reset_index()
capacity18 = result18.iloc[:, 3]
first_element18 = capacity18.iloc[0]
soh18 = (capacity18 / first_element18)


'''
plt.figure(figsize=(8, 6))
plt.plot(soh15, '#EE2928', label='tj15')
plt.plot(soh16, '#A55BA4', label='tj16')
plt.plot(soh18, 'b', label='tj18')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''


selected_columns1 = [0,2,4,8]
tj15=cy15.iloc[:, selected_columns1]
tj16=cy16.iloc[:, selected_columns1]
tj18=cy18.iloc[:, selected_columns1]

v15 = tj15[(tj15['Ecell/V'] > 3.3999) & (tj15['Ecell/V'] < 3.720)& (tj15['Q discharge/mA.h'] < 10)]
v16 = tj16[(tj16['Ecell/V'] > 3.3999) & (tj16['Ecell/V'] < 3.720)& (tj16['Q discharge/mA.h'] < 10)]
v18 = tj18[(tj18['Ecell/V'] > 3.3999) & (tj18['Ecell/V'] < 3.720)& (tj18['Q discharge/mA.h'] < 10)]

fv15 = v15.groupby('cycle number').first().reset_index()
fvt15 = fv15.iloc[:, 1]
fv16 = v16.groupby('cycle number').first().reset_index()
fvt16 = fv16.iloc[:, 1]
fv18= v18.groupby('cycle number').first().reset_index()
fvt18 = fv18.iloc[:, 1]



last_v15 = v15.groupby('cycle number').last().reset_index()
last_vt15 = last_v15.iloc[:, 1]
last_v16 = v16.groupby('cycle number').last().reset_index()
last_vt16 = last_v16.iloc[:, 1]
last_v18 = v18.groupby('cycle number').last().reset_index()
last_vt18 = last_v18.iloc[:, 1]

dyj15=last_vt15-fvt15
dyj16=last_vt16-fvt16
dyj18=last_vt18-fvt18

def smooth_1d_array(data, frac=0.2):
    # 使用 LOWESS 方法对数据进行平滑处理
    lowess_result = sm.nonparametric.lowess(data, np.arange(len(data)), frac=frac)
    smoothed_data = lowess_result[:, 1]  # 只取平滑后的y值

    return smoothed_data

a7=smooth_1d_array(dyj16,frac=0.2)
a5=smooth_1d_array(dyj15,frac=0.2)
a8=smooth_1d_array(dyj18,frac=0.2)

'''
min_val = np.min(a5)
max_val = np.max(a5)
s5 = (a5 - min_val) / (max_val - min_val)

min_val7 = np.min(a7)
max_val7 = np.max(a7)
s7 = (a7 - min_val) / (max_val - min_val)

min_val8 = np.min(a8)
max_val8 = np.max(a8)
s8 = (a8 - min_val) / (max_val - min_val)
'''



'''
np.savetxt('D:/desktop/MMD_LSTM/a7.csv', a7, delimiter=',')
np.savetxt('D:/desktop/MMD_LSTM/a5.csv', a5, delimiter=',')
'''


'''
a7=a7[:300]
a5=a5[:300]
np.savetxt('D:/desktop/MMD_LSTM/mmd7.csv', a7, delimiter=',')
np.savetxt('D:/desktop/MMD_LSTM/mmd5.csv', a5, delimiter=',')
'''




#soh16_=soh16.iloc[300:]
#soh16_.to_csv('C:/test/soh16_.csv', index=False)

'''
soh16=soh16.head(300)
soh15=soh15.head(300)
soh15.to_csv('D:/desktop/MMD_LSTM/mmdsoh15.csv', index=False)
soh16.to_csv('D:/desktop/MMD_LSTM/mmdsoh16.csv', index=False)
'''
soh15.to_csv('D:/desktop/MMD_LSTM/soh15.csv', index=False)
soh16.to_csv('D:/desktop/MMD_LSTM/soh16.csv', index=False)
