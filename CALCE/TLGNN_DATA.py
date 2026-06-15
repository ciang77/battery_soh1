import pandas as pd

import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family'] = 'Times New Roman'
dir_path1 = r'D:/PyCharm/code/py_project/CALCE/CS2_35.csv'  # CSV 文件路径
dir_path2 = r'D:/PyCharm/code/py_project/CALCE/CS2_36.csv'
dir_path3 = r'D:/PyCharm/code/py_project/CALCE/CS2_37.csv'
dir_path4 = r'D:/PyCharm/code/py_project/CALCE/CS2_38.csv'

df1 = pd.read_csv(dir_path1)
df2 = pd.read_csv(dir_path2)
df3 = pd.read_csv(dir_path3)
df4 = pd.read_csv(dir_path4)

soh1=df1["SoH"]
soh2=df2["SoH"]
soh3=df3["SoH"]
soh4=df4["SoH"]

res=df1["resistance"]

plt.figure(figsize=(8, 6))
plt.plot(soh2, '#EE6F68', label='CS2-35', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/CALCE.svg', dpi=300, bbox_inches='tight')
plt.show()




target_labels1 = df1.iloc[:, 2]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)

target_labels2 = df2.iloc[:, 2]
first_element2 = target_labels2.iloc[0]
pre_soh2 = (target_labels2 / first_element2)

target_labels3 = df3.iloc[:, 2]
first_element3 = target_labels3.iloc[0]
pre_soh3 = (target_labels3 / first_element3)

target_labels4 = df4.iloc[:, 2]
first_element4 = target_labels4.iloc[0]
pre_soh4 = (target_labels4 / first_element4)


# h1 = res.corr(pre_soh1)
# print("等压降时间：", h1)
#
# ccct=df1["CCCT"]
# cvct=df1["CVCT"]
#
# h2 = ccct.corr(pre_soh1)
# print("等压降时间：", h2)
# h3 = cvct.corr(pre_soh1)
# print("等压降时间：", h3)

plt.figure(figsize=(8, 6))
plt.plot(pre_soh1, '#EE6F68', label='CS2-35', linewidth=2)
plt.plot(pre_soh2, '#90CCC4', label='CS2-36', linewidth=2)
plt.plot(pre_soh3, '#BD7694', label='CS2-37', linewidth=2)
plt.plot(pre_soh4, '#B5CD51', label='CS2-38', linewidth=2)
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
# plt.savefig('D:/desktop/CALCE.svg', dpi=300, bbox_inches='tight')
plt.show()