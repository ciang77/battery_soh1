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
nasasoh5=pd.read_csv('D:/desktop/graph/nasa5_soh.csv')
nasasoh5=nasasoh5['capacity']

nasasoh7=pd.read_csv('D:/desktop/graph/nasa7_soh.csv')
nasasoh7=nasasoh7['capacity']

nasapre=pd.read_csv('D:/desktop/nasa_graphsage/0.3_nasa/NASA_30%_1.csv')
nasapre=nasapre['Prediction']

nasapre1=pd.read_csv('D:/desktop/nasa_graphsage/0.3_nasa/NASA_30%_8.csv')
nasapre1=nasapre1['Prediction']

nasapre2=pd.read_csv('D:/desktop/nasa_graphsage/0.3_nasa/NASA_30%_19.csv')
nasapre2=nasapre2['Prediction']

nasapre3=pd.read_csv('D:/desktop/nasa_graphsage/0.3_nasa/NASA_30%_24.csv')
nasapre3=nasapre3['Prediction']

nasapre4=pd.read_csv('D:/desktop/nasa_graphsage/0.3_nasa/NASA_30%_31.csv')
nasapre4=nasapre4['Prediction']

nasapre5=pd.read_csv('D:/desktop/nasa_graphsage/0.3_nasa/NASA_30%_33.csv')
nasapre5=nasapre5['Prediction']

######

plt.plot(nasapre, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre1, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.plot(nasasoh7, label='train_label', color='k')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre2, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre3, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre4, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre5, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()



mse = mean_squared_error(nasapre, nasasoh5)
mse1 = mean_squared_error(nasapre1, nasasoh5)
mse2= mean_squared_error(nasapre2, nasasoh5)
mse3 = mean_squared_error(nasapre3, nasasoh5)
mse4 = mean_squared_error(nasapre4, nasasoh5)
mse5 = mean_squared_error(nasapre5, nasasoh5)
# 计算rmse
rmse = np.sqrt(np.mean((nasasoh5 - nasapre) ** 2))
rmse1 = np.sqrt(np.mean((nasasoh5 - nasapre1) ** 2))
rmse2 = np.sqrt(np.mean((nasasoh5 - nasapre2) ** 2))
rmse3 = np.sqrt(np.mean((nasasoh5 - nasapre3) ** 2))
rmse4 = np.sqrt(np.mean((nasasoh5 - nasapre4) ** 2))
rmse5 = np.sqrt(np.mean((nasasoh5 - nasapre5) ** 2))

# 计算mae
absolute_errors = np.abs(nasapre - nasasoh5)
mae = np.mean(absolute_errors)

absolute_errors1 = np.abs(nasapre1 - nasasoh5)
mae1 = np.mean(absolute_errors1)

absolute_errors2 = np.abs(nasapre2 - nasasoh5)
mae2 = np.mean(absolute_errors2)

absolute_errors3 = np.abs(nasapre3 - nasasoh5)
mae3 = np.mean(absolute_errors3)

absolute_errors4 = np.abs(nasapre4 - nasasoh5)
mae4 = np.mean(absolute_errors4)

absolute_errors5 = np.abs(nasapre5 - nasasoh5)
mae5 = np.mean(absolute_errors5)
# 计算mape
ape = np.abs((nasasoh5 -nasapre) / nasasoh5)
mape = np.mean(ape) * 100

ape1 = np.abs((nasasoh5 -nasapre1) / nasasoh5)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((nasasoh5 -nasapre2) / nasasoh5)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((nasasoh5 -nasapre3) / nasasoh5)
mape3 = np.mean(ape3) * 100

ape4= np.abs((nasasoh5 -nasapre4) / nasasoh5)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((nasasoh5 -nasapre5) / nasasoh5)
mape5 = np.mean(ape5) * 100
# 计算R^2
from sklearn.metrics import r2_score

r_squared = r2_score(nasasoh5,nasapre)
r_squared1 = r2_score(nasasoh5,nasapre1)
r_squared2 = r2_score(nasasoh5,nasapre2)
r_squared3 = r2_score(nasasoh5,nasapre3)
r_squared4 = r2_score(nasasoh5,nasapre4)
r_squared5 = r2_score(nasasoh5,nasapre5)

rmse_a=(rmse + rmse1 + rmse2 + rmse3 + rmse4 +rmse5) / 6
mae_a=(mae + mae1 + mae2 + mae3 + mae4 +mae5) / 6
mape_a=(mape + mape1 + mape2 + mape3 + mape4 +mape5) / 6
r_squared_a=(r_squared + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5) / 6
print('Test MAE: %.6f' % mae)


