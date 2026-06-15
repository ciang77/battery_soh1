import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from matplotlib.font_manager import FontProperties
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *
from sklearn.metrics import mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'

nasasoh51=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.3.csv')
nasasoh51=nasasoh51['capacity']

nasasoh5=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.7.csv')
nasasoh5=nasasoh5['capacity']

cnnlstm=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_cnn+lstm.csv')
cnnpre=cnnlstm['0']

graphsage=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_graphsage_1.csv')
graphsagepre=graphsage['Prediction']

soh7=pd.read_csv('D:/desktop/result/nasa/nasa7_soh.csv')
soh7=soh7['capacity']
soh5=pd.read_csv('D:/desktop/result/nasa/nasa5_soh.csv')
soh5=soh5['capacity']
nasapre3=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_5.csv')
nasapre3=nasapre3['Prediction']


# 设置宋体字体属性
font_simsun = FontProperties(fname='C:/Windows/Fonts/simsun.ttc')

plt.figure(figsize=(8, 6))
combined_data1 = nasasoh51.append(nasapre3)
line_1, = plt.plot(soh5,'k-o', label='真实值',markevery=5)
line_3, = plt.plot(range(49, 168),graphsagepre[49:], 'k', label='GraphSAGE')
line_4, = plt.plot(range(49, 168),combined_data1[49:], 'gray', label='TL+GraphSAGE')

plt.ylabel('SOH(%)', fontsize = 30)
plt.xlabel('循环次数', fontsize = 30, fontproperties=font_simsun)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize =30,framealpha=0,handlelength=1, handleheight=1, prop=font_simsun)
plt.tick_params(axis='both', which='major', labelsize=30)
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
line_1, = plt.plot(mitsoh5,'k-o', label='Actual',markevery=55)
line_3, = plt.plot(range(236, 785),graphsagepremit[236:], 'k', label='GraphSAGE')
line_4, = plt.plot(range(236,785),mitpre4[0:], 'gray', label='TL+GraphSAGE')

plt.ylabel('SOH(%)', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/MODEL_COMPARE_mit.svg', dpi=300, bbox_inches='tight')
plt.show()

