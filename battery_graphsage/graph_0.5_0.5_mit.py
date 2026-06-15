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
mitsoh5=pd.read_csv('D:/desktop/mitsoh34.csv')
mitsoh5=mitsoh5['Discharge_Capacity']

mitsoh7=pd.read_csv('D:/desktop/mitsoh42.csv')
mitsoh7=mitsoh7['Discharge_Capacity']

mitpre=pd.read_csv('D:/desktop/mit_graphsage/0.5_mit/MIT_30%_5.csv')
mitpre=mitpre['Prediction']

mitpre1=pd.read_csv('D:/desktop/mit_graphsage/0.5_mit/MIT_30%_6.csv')
mitpre1=mitpre1['Prediction']

mitpre2=pd.read_csv('D:/desktop/mit_graphsage/0.5_mit/MIT_30%_12.csv')
mitpre2=mitpre2['Prediction']

mitpre3=pd.read_csv('D:/desktop/mit_graphsage/0.5_mit/MIT_30%_13.csv')
mitpre3=mitpre3['Prediction']

mitpre4=pd.read_csv('D:/desktop/mit_graphsage/0.5_mit/MIT_30%_14.csv')
mitpre4=mitpre4['Prediction']

mitpre5=pd.read_csv('D:/desktop/mit_graphsage/0.5_mit/MIT_30%_19.csv')
mitpre5=mitpre5['Prediction']

######


plt.plot(mitpre1, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre2, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')

plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre3, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre4, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')
plt.plot(mitsoh7, label='train_label', color='k')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(mitpre5, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()




mse = mean_squared_error(mitpre, mitsoh5)
mse1 = mean_squared_error(mitpre1, mitsoh5)
mse2= mean_squared_error(mitpre2, mitsoh5)
mse3 = mean_squared_error(mitpre3, mitsoh5)
mse4 = mean_squared_error(mitpre4, mitsoh5)
mse5 = mean_squared_error(mitpre5, mitsoh5)
# 计算rmse
rmse = np.sqrt(np.mean((mitsoh5 - mitpre) ** 2))
rmse1 = np.sqrt(np.mean((mitsoh5 - mitpre1) ** 2))
rmse2 = np.sqrt(np.mean((mitsoh5 - mitpre2) ** 2))
rmse3 = np.sqrt(np.mean((mitsoh5 - mitpre3) ** 2))
rmse4 = np.sqrt(np.mean((mitsoh5 - mitpre4) ** 2))
rmse5 = np.sqrt(np.mean((mitsoh5 - mitpre5) ** 2))

# 计算mae
absolute_errors = np.abs(mitpre - mitsoh5)
mae = np.mean(absolute_errors)

absolute_errors1 = np.abs(mitpre1 - mitsoh5)
mae1 = np.mean(absolute_errors1)

absolute_errors2 = np.abs(mitpre2 - mitsoh5)
mae2 = np.mean(absolute_errors2)

absolute_errors3 = np.abs(mitpre3 - mitsoh5)
mae3 = np.mean(absolute_errors3)

absolute_errors4 = np.abs(mitpre4 - mitsoh5)
mae4 = np.mean(absolute_errors4)

absolute_errors5 = np.abs(mitpre5 - mitsoh5)
mae5 = np.mean(absolute_errors5)
# 计算mape
ape = np.abs((mitsoh5 -mitpre) / mitsoh5)
mape = np.mean(ape) * 100

ape1 = np.abs((mitsoh5 -mitpre1) / mitsoh5)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((mitsoh5 -mitpre2) / mitsoh5)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((mitsoh5 -mitpre3) / mitsoh5)
mape3 = np.mean(ape3) * 100

ape4= np.abs((mitsoh5 -mitpre4) / mitsoh5)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((mitsoh5 -mitpre5) / mitsoh5)
mape5 = np.mean(ape5) * 100
# 计算R^2
from sklearn.metrics import r2_score

r_squared = r2_score(mitsoh5,mitpre)
r_squared1 = r2_score(mitsoh5,mitpre1)
r_squared2 = r2_score(mitsoh5,mitpre2)
r_squared3 = r2_score(mitsoh5,mitpre3)
r_squared4 = r2_score(mitsoh5,mitpre4)
r_squared5 = r2_score(mitsoh5,mitpre5)

rmse_a=(rmse + rmse1 + rmse2 + rmse3 + rmse4 +rmse5) / 6
mae_a=(mae + mae1 + mae2 + mae3 + mae4 +mae5) / 6
mape_a=(mape + mape1 + mape2 + mape3 + mape4 +mape5) / 6
r_squared_a=(r_squared + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5) / 6
print('Test MAE: %.6f' % mae)


