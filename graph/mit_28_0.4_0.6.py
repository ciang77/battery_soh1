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
mitsoh2=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/mitsoh0.4.csv')
mitsoh2=mitsoh2['Discharge_Capacity']

mitsoh28=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/mitsoh0.6.csv')
mitsoh28=mitsoh28['Discharge_Capacity']

mitsoh42=pd.read_csv('D:/desktop/result/mit/mitsoh42.csv')
mitsoh42=mitsoh42['Discharge_Capacity']

mitpre=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_14.csv')
mitpre=mitpre['Prediction']

mitpre1=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_46.csv')
mitpre1=mitpre1['Prediction']

mitpre2=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_81.csv')
mitpre2=mitpre2['Prediction']

mitpre3=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_84.csv')
mitpre3=mitpre3['Prediction']

mitpre4=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_98.csv')
mitpre4=mitpre4['Prediction']

mitpre5=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_92.csv')
mitpre5=mitpre5['Prediction']

mitpre6=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_100.csv')
mitpre6=mitpre6['Prediction']

mitpre7=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_101.csv')
mitpre7=mitpre7['Prediction']

mitpre8=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_58.csv')
mitpre8=mitpre8['Prediction']

mitpre9=pd.read_csv('D:/desktop/result/mit_28/0.4_0.6/test_pre_63.csv')
mitpre9=mitpre9['Prediction']
######

train = len(mitsoh2)
pre = train + len(mitpre6)
plt.figure(figsize=(8, 6))
line_1, = plt.plot(mitsoh42, '#6DBD44', label='Train', linewidth=2)
line_2, = plt.plot(np.arange(len(mitsoh2), len(mitsoh2) + len(mitsoh28)), mitsoh28,'#64C9D4', label='Actual', linewidth=2)
line_3, = plt.plot(np.arange(train, pre), mitpre2, '#EE2928', label='Prediction', linewidth=2)
line_4, = plt.plot(mitsoh2, '#A55BA4', label='Fine-tuning Train', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/mit28_40%.svg', dpi=300, bbox_inches='tight')
plt.show()

######
plt.plot(mitpre, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre1, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre2, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre3, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre4, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre5, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre6, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre7, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre8, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre9, label='Predictions', color='r')
plt.plot(mitsoh28, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()





mse = mean_squared_error(mitpre, mitsoh28)
mse1 = mean_squared_error(mitpre1, mitsoh28)
mse2= mean_squared_error(mitpre2, mitsoh28)
mse3 = mean_squared_error(mitpre3, mitsoh28)
mse4 = mean_squared_error(mitpre4, mitsoh28)
mse5 = mean_squared_error(mitpre5, mitsoh28)
mse6 = mean_squared_error(mitpre6, mitsoh28)
mse7 = mean_squared_error(mitpre7, mitsoh28)
mse8 = mean_squared_error(mitpre8, mitsoh28)
mse9= mean_squared_error(mitpre9, mitsoh28)



# 计算rmse
rmse = np.sqrt(np.mean((mitsoh28 - mitpre) ** 2))
rmse1 = np.sqrt(np.mean((mitsoh28 - mitpre1) ** 2))
rmse2 = np.sqrt(np.mean((mitsoh28 - mitpre2) ** 2))
rmse3 = np.sqrt(np.mean((mitsoh28 - mitpre3) ** 2))
rmse4 = np.sqrt(np.mean((mitsoh28 - mitpre4) ** 2))
rmse5 = np.sqrt(np.mean((mitsoh28 - mitpre5) ** 2))
rmse6 = np.sqrt(np.mean((mitsoh28 - mitpre6) ** 2))
rmse7 = np.sqrt(np.mean((mitsoh28 - mitpre7) ** 2))
rmse8 = np.sqrt(np.mean((mitsoh28 - mitpre8) ** 2))
rmse9 = np.sqrt(np.mean((mitsoh28 - mitpre9) ** 2))

# 计算mae
absolute_errors = np.abs(mitpre - mitsoh28)
mae = np.mean(absolute_errors)

absolute_errors1 = np.abs(mitpre1 - mitsoh28)
mae1 = np.mean(absolute_errors1)

absolute_errors2 = np.abs(mitpre2 - mitsoh28)
mae2 = np.mean(absolute_errors2)

absolute_errors3 = np.abs(mitpre3 - mitsoh28)
mae3 = np.mean(absolute_errors3)

absolute_errors4 = np.abs(mitpre4 - mitsoh28)
mae4 = np.mean(absolute_errors4)

absolute_errors5 = np.abs(mitpre5 - mitsoh28)
mae5 = np.mean(absolute_errors5)

absolute_errors6 = np.abs(mitpre6 - mitsoh28)
mae6 = np.mean(absolute_errors6)

absolute_errors7 = np.abs(mitpre7 - mitsoh28)
mae7= np.mean(absolute_errors7)

absolute_errors8 = np.abs(mitpre8 - mitsoh28)
mae8 = np.mean(absolute_errors8)

absolute_errors9 = np.abs(mitpre9 - mitsoh28)
mae9= np.mean(absolute_errors9)

# 计算mape
ape = np.abs((mitsoh28 -mitpre) / mitsoh28)
mape = np.mean(ape) * 100

ape1 = np.abs((mitsoh28 -mitpre1) / mitsoh28)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((mitsoh28 -mitpre2) / mitsoh28)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((mitsoh28 -mitpre3) / mitsoh28)
mape3 = np.mean(ape3) * 100

ape4= np.abs((mitsoh28 -mitpre4) / mitsoh28)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((mitsoh28 -mitpre5) / mitsoh28)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((mitsoh28 -mitpre6) / mitsoh28)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((mitsoh28 -mitpre7) / mitsoh28)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((mitsoh28 -mitpre8) / mitsoh28)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((mitsoh28 -mitpre9) / mitsoh28)
mape9 = np.mean(ape9) * 100
# 计算R^2
from sklearn.metrics import r2_score

r_squared = r2_score(mitsoh28,mitpre)
r_squared1 = r2_score(mitsoh28,mitpre1)
r_squared2 = r2_score(mitsoh28,mitpre2)
r_squared3 = r2_score(mitsoh28,mitpre3)
r_squared4 = r2_score(mitsoh28,mitpre4)
r_squared5 = r2_score(mitsoh28,mitpre5)
r_squared6 = r2_score(mitsoh28,mitpre6)
r_squared7 = r2_score(mitsoh28,mitpre7)
r_squared8 = r2_score(mitsoh28,mitpre8)
r_squared9 = r2_score(mitsoh28,mitpre9)

rmse_a=(rmse + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10
print('Test MAE: %.6f' % mae)


