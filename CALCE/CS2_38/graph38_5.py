
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'

#####
soh37=pd.read_csv('D:/desktop/CALCE/cs37.csv')
soh37=soh37['capacity']

pre35_3=pd.read_csv('D:/desktop/CALCE/cs38-0.5.csv')
pre35_3=pre35_3['capacity']

pre35_7=pd.read_csv('D:/desktop/CALCE/cs38-0.50.csv')
pre35_7=pre35_7['capacity']
pre35_7 = pre35_7.iloc[:-10]

yhat=pd.read_csv('D:/desktop/CALCE/yhat_38_1_0.5.csv')
yhat=yhat['y_pred']

import matplotlib.pyplot as plt
import pandas as pd

# 假设 pre35_3, pre35_7, yhat 都是 Series
# 重新设置索引，让它们连续递增
pre35_3 = pre35_3.reset_index(drop=True)
pre35_7 = pre35_7.reset_index(drop=True)


yhat = pd.Series(yhat).reset_index(drop=True)
pre35_7.index = range(len(pre35_3), len(pre35_3) + len(pre35_7))
yhat.index = range(len(pre35_3), len(pre35_3) + len(yhat))

plt.figure(figsize=(8, 6))

plt.plot(soh37, '#6DBD44', label='Train', linewidth=2)
plt.plot(pre35_7.index, pre35_7, '#64C9D4', label='Actual', linewidth=2)
plt.plot(yhat.index, yhat, '#EE2928', label='Prediction', linewidth=2)
plt.plot(pre35_3.index, pre35_3, '#A55BA4', label='Fine-tuning Train', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/cs38_5.svg', dpi=300, bbox_inches='tight')
plt.show()






