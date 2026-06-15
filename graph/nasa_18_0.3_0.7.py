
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
nasasoh51=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/nasasoh0.3.csv')
nasasoh51=nasasoh51['capacity']

nasasoh5=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/nasasoh0.7.csv')
nasasoh5=nasasoh5['capacity']

soh7=pd.read_csv('D:/desktop/result/nasa/nasa7_soh.csv')
soh7=soh7['capacity']
soh5=pd.read_csv('D:/desktop/result/nasa/nasa5_soh.csv')
soh5=soh5['capacity']
soh18=pd.read_csv('D:/desktop/result/nasa/nasa18_soh.csv')
soh18=soh18['capacity']

nasapre=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_5.csv')
nasapre=nasapre['Prediction']

nasapre1=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_27.csv')
nasapre1=nasapre1['Prediction']

nasapre2=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_34.csv')
nasapre2=nasapre2['Prediction']

nasapre3=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_59.csv')
nasapre3=nasapre3['Prediction']

nasapre4=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_62.csv')
nasapre4=nasapre4['Prediction']

nasapre5=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_79.csv')
nasapre5=nasapre5['Prediction']

nasapre6=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_41.csv')
nasapre6=nasapre6['Prediction']

nasapre7=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_17.csv')
nasapre7=nasapre7['Prediction']

nasapre8=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_15.csv')
nasapre8=nasapre8['Prediction']

nasapre9=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/test_pre_23.csv')
nasapre9=nasapre9['Prediction']

nasatrain=pd.read_csv('D:/desktop/result/nasa_18/0.3_0.7/finetune_pre_23.csv')
nasatrain=nasatrain['Prediction']
######
plt.figure(figsize=(8, 6))
combined_data1 = nasasoh51.append(nasapre4)
line_1, = plt.plot(soh7, '#6DBD44', label='Train', linewidth=2)
line_2, = plt.plot(range(39, 132),soh18[39:],'#64C9D4', label='Actual', linewidth=2)
line_3, = plt.plot(range(39, 132),combined_data1[39:], '#EE2928', label='Prediction', linewidth=2)
line_4, = plt.plot(range(40),combined_data1[:40], '#A55BA4', label='Fine-tuning Train', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/nasa18_30%.svg', dpi=300, bbox_inches='tight')
plt.show()

line_1, = plt.plot(soh5, '#C0321A', label='real')
start_x_prediction_test = len(nasatrain)
end_x_prediction_test = start_x_prediction_test + len(nasapre8)
line_3, = plt.plot(np.arange(start_x_prediction_test, end_x_prediction_test), nasapre8,'#863fc6', label='pre')
plt.xlabel('Cycle', fontsize=16, fontname='Times New Roman')
plt.ylabel('Soh', fontsize=16, fontname='Times New Roman')
plt.legend(loc='upper right')
plt.show()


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

plt.plot(nasapre6, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre7, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre8, label='Predictions', color='r')
plt.plot(nasasoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()

plt.plot(nasapre9, label='Predictions', color='r')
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
mse6 = mean_squared_error(nasapre6, nasasoh5)
mse7 = mean_squared_error(nasapre7, nasasoh5)
mse8 = mean_squared_error(nasapre8, nasasoh5)
mse9= mean_squared_error(nasapre9, nasasoh5)



# 计算rmse
rmse = np.sqrt(np.mean((nasasoh5 - nasapre) ** 2))
rmse1 = np.sqrt(np.mean((nasasoh5 - nasapre1) ** 2))
rmse2 = np.sqrt(np.mean((nasasoh5 - nasapre2) ** 2))
rmse3 = np.sqrt(np.mean((nasasoh5 - nasapre3) ** 2))
rmse4 = np.sqrt(np.mean((nasasoh5 - nasapre4) ** 2))
rmse5 = np.sqrt(np.mean((nasasoh5 - nasapre5) ** 2))
rmse6 = np.sqrt(np.mean((nasasoh5 - nasapre6) ** 2))
rmse7 = np.sqrt(np.mean((nasasoh5 - nasapre7) ** 2))
rmse8 = np.sqrt(np.mean((nasasoh5 - nasapre8) ** 2))
rmse9 = np.sqrt(np.mean((nasasoh5 - nasapre9) ** 2))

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

absolute_errors6 = np.abs(nasapre6 - nasasoh5)
mae6 = np.mean(absolute_errors6)

absolute_errors7 = np.abs(nasapre7 - nasasoh5)
mae7= np.mean(absolute_errors7)

absolute_errors8 = np.abs(nasapre8 - nasasoh5)
mae8 = np.mean(absolute_errors8)

absolute_errors9 = np.abs(nasapre9 - nasasoh5)
mae9= np.mean(absolute_errors9)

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

ape6 = np.abs((nasasoh5 -nasapre6) / nasasoh5)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((nasasoh5 -nasapre7) / nasasoh5)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((nasasoh5 -nasapre8) / nasasoh5)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((nasasoh5 -nasapre9) / nasasoh5)
mape9 = np.mean(ape9) * 100
# 计算R^2
from sklearn.metrics import r2_score

r_squared = r2_score(nasasoh5,nasapre)
r_squared1 = r2_score(nasasoh5,nasapre1)
r_squared2 = r2_score(nasasoh5,nasapre2)
r_squared3 = r2_score(nasasoh5,nasapre3)
r_squared4 = r2_score(nasasoh5,nasapre4)
r_squared5 = r2_score(nasasoh5,nasapre5)
r_squared6 = r2_score(nasasoh5,nasapre6)
r_squared7 = r2_score(nasasoh5,nasapre7)
r_squared8 = r2_score(nasasoh5,nasapre8)
r_squared9 = r2_score(nasasoh5,nasapre9)


rmse_a=(rmse + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10
print('Test MAE: %.6f' % mae)


