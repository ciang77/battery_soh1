import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

plt.rcParams['font.family'] = 'Times New Roman'
channel1=pd.read_csv('D:/desktop/battery/ch1.csv', encoding='utf-8')
cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)

select_line=[1,4,6,7,8]
cap1=cap1.iloc[:,select_line]

cap1csv=cap1[cap1["循环号"]==196]
columns_to_format = ['电流(A)', '电压(V)', '容量(Ah)']
cap1csv[columns_to_format] = cap1csv[columns_to_format].applymap(lambda x: f"{x:.4f}")


result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 4]

first_element16 = capacity1.iloc[0]
soh1 = (capacity1 / first_element16)



soh1.to_csv('D:/desktop/soh1.csv', index=False, encoding='utf-8')
cap1csv.to_csv('D:/desktop/ch1.csv', index=False, encoding='utf-8')
import pandas as pd