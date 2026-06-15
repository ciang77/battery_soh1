import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')


# 从 CSV 文件中读取数据到 DataFrame
df35 = pd.read_csv('D:/desktop/CS2_35.csv',header=0)
soh35=pd.read_csv('D:/desktop/CACLE/CS2_35.csv',header=0)

capacity35=soh35.iloc[:,2]
first_element34 = capacity35.iloc[0]
soh35 = (capacity35 / first_element34)

plt.figure(figsize=(8, 6))
plt.plot(soh35, 'r',  label='soh')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()

selected_columns1 = [0,2]
voltage35=df35.iloc[:,selected_columns1]
voltage35= voltage35[(voltage35['Voltage(V)'] >= 3.8) & (voltage35['Voltage(V)'] <= 4.1)]

grouped_data = voltage35.groupby('Cycle_Index')['Voltage(V)']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]
feature = np.array(cycles_data)


plt.figure(figsize=(8, 6))
for i in range(len(feature)):
    plt.plot(feature[i], label=f'Row {i+1}')

plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

print(df35.head())