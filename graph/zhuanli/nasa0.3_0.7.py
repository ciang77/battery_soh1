import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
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

#####
nasasoh51=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.3.csv')
nasasoh51=nasasoh51['capacity']

nasasoh5=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.7.csv')
nasasoh5=nasasoh5['capacity']

soh7=pd.read_csv('D:/desktop/result/nasa/nasa7_soh.csv')
soh7=soh7['capacity']
soh5=pd.read_csv('D:/desktop/result/nasa/nasa5_soh.csv')
soh5=soh5['capacity']

nasapre=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_2.csv')
nasapre=nasapre['Prediction']

nasapre1=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_3.csv')
nasapre1=nasapre1['Prediction']

nasapre2=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_4.csv')
nasapre2=nasapre2['Prediction']

nasapre3=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_5.csv')
nasapre3=nasapre3['Prediction']

nasapre4=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_12.csv')
nasapre4=nasapre4['Prediction']

nasapre5=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_13.csv')
nasapre5=nasapre5['Prediction']

nasapre6=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_14.csv')
nasapre6=nasapre6['Prediction']

nasapre7=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_17.csv')
nasapre7=nasapre7['Prediction']

nasapre8=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_23.csv')
nasapre8=nasapre8['Prediction']

nasapre9=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_24.csv')
nasapre9=nasapre9['Prediction']

nasatrain=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/finetune_pre_23.csv')
nasatrain=nasatrain['Prediction']
######
plt.figure(figsize=(8, 6))
combined_data1 = nasasoh51.append(nasapre3)
line_1, = plt.plot(soh7, 'k-o', label='Source',markevery=5)
line_2, = plt.plot(range(49, 168),soh5[49:],'gray', label='Target')
line_3, = plt.plot(range(49, 168),combined_data1[49:],'k', label='Prediction')
line_4, = plt.plot(range(50),combined_data1[:50], 'gray',  marker='o', label='Fine-tuning Train',markevery=5)

plt.ylabel('SOH(%)', fontsize = 30)
plt.xlabel('Cycle Num', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left',  fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.savefig('D:/desktop/nasa_30%.svg', dpi=300, bbox_inches='tight')
plt.show()


