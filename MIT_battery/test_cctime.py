import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz



df5 = pd.read_csv('D:/desktop/ch5.csv')

df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]


result5 = df5.groupby('Cycle_Index').last().reset_index()

# 计算SOH

capacity5=result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

# 提取特征，最大温度对应的时间
selected_columns = [1,5,6,7,14]


charge5 = df5[(df5['Discharge_Capacity']<= 0.0001)]
charge5=charge5.iloc[:, selected_columns]

volt = charge5[charge5['Cycle_Index'] == 2].iloc[:, 3]
curr=charge5[charge5['Cycle_Index'] == 2].iloc[:, 2]

plt.plot(volt, label='volt', color='g')
plt.ylabel('volt', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='lower right')
plt.show()

plt.plot(curr, label='volt', color='g')
plt.ylabel('curr', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='lower right')
plt.show()

print(111)


