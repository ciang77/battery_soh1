import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'
#
# nasasoh51=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.3.csv')
# nasasoh51=nasasoh51['capacity']
#
# nasasoh5=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.7.csv')
# nasasoh5=nasasoh5['capacity']
#
# cnnlstm=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_cnn+lstm.csv')
# cnnpre=cnnlstm['0']
#
# graphsage=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_graphsage_1.csv')
# graphsagepre=graphsage['Prediction']
#
# soh7=pd.read_csv('D:/desktop/result/nasa/nasa7_soh.csv')
# soh7=soh7['capacity']
# soh5=pd.read_csv('D:/desktop/result/nasa/nasa5_soh.csv')
# soh5=soh5['capacity']
# nasapre3=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_5.csv')
# nasapre3=nasapre3['Prediction']




soh37=pd.read_csv('D:/desktop/CALCE/cs37.csv')
soh37=soh37['capacity']

pre35_3=pd.read_csv('D:/desktop/CALCE/cs35-0.3.csv')
pre35_3=pre35_3['capacity']

pre35_7=pd.read_csv('D:/desktop/CALCE/cs35-0.7.csv')
pre35_7=pre35_7['capacity']
pre35_7 = pre35_7.iloc[:-10]

yhat=pd.read_csv('D:/desktop/CALCE/yhat_35_1_0.3.csv')
yhat=yhat['y_pred']

yhat1=pd.read_csv('D:/desktop/yhat_35.csv')
yhat1=yhat1['y_pred']

import matplotlib.pyplot as plt
import pandas as pd
combined = pd.concat([pre35_3, pre35_7], ignore_index=True)
# 假设 pre35_3, pre35_7, yhat 都是 Series
# 重新设置索引，让它们连续递增
pre35_3 = pre35_3.reset_index(drop=True)
pre35_7 = pre35_7.reset_index(drop=True)


yhat = pd.Series(yhat).reset_index(drop=True)
yhat1 = pd.Series(yhat1).reset_index(drop=True)


pre35_7.index = range(len(pre35_3), len(pre35_3) + len(pre35_7))

yhat.index = range(len(pre35_3), len(pre35_3) + len(yhat))
yhat.index1 = range(len(pre35_3), len(pre35_3) + len(yhat1))
plt.figure(figsize=(8, 6))


plt.plot( combined, '#6DBD44', label='Actual', linewidth=2)
plt.plot(yhat.index1, yhat1, '#64C9D4', label='GraphSAGE', linewidth=2)
plt.plot(yhat.index, yhat, '#EE2928', label='TL+GraphSAGE', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/CALCE.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))
combined_data1 = nasasoh51.append(nasapre3)
line_1, = plt.plot(soh5,'#6DBD44', label='Actual', linewidth=2)
line_3, = plt.plot(range(49, 168),graphsagepre[49:], '#64C9D4', label='GraphSAGE', linewidth=2)
line_4, = plt.plot(range(49, 168),combined_data1[49:], '#EE2928', label='TL+GraphSAGE', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle ', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/MODEL_COMPARE.svg', dpi=300, bbox_inches='tight')
plt.show()


graphsagemit=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_graphsage_mit_10.csv')
graphsagepremit=graphsagemit['Prediction']

mitpre4=pd.read_csv('D:/desktop/result/mit_5/0.3_0.7/test_pre_10.csv')
mitpre4=mitpre4['Prediction']

mitsoh2=pd.read_csv('D:/desktop/result/mit_5/0.3_0.7/mitsoh0.3.csv')
mitsoh2=mitsoh2['Discharge_Capacity']

mitsoh5=pd.read_csv('D:/desktop/result/mit/mitsoh5.csv')
mitsoh5=mitsoh5['Discharge_Capacity']

plt.figure(figsize=(8, 6))
line_1, = plt.plot(mitsoh5,'#6DBD44', label='Actual', linewidth=2)
line_3, = plt.plot(range(236, 785),graphsagepremit[236:], '#64C9D4', label='GraphSAGE', linewidth=2)
line_4, = plt.plot(range(236,785),mitpre4[0:], '#EE2928', label='TL+GraphSAGE', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle ', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/MODEL_COMPARE_mit.svg', dpi=300, bbox_inches='tight')
plt.show()