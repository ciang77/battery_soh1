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
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'


#45_18_8

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/tj18_tj8.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/tj18_tj8_2.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/tj18_tj8_6.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/tj18_tj8_9.csv')

label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_18_8/act8.csv', header=None)
label8=label8.iloc[:, 0]

pre1=nca18_8.iloc[:, 0]
pre2=nca18_8.iloc[:, 2]

pre3=nca18_8_1.iloc[:, 0]
pre4=nca18_8_1.iloc[:, 1]
pre5=nca18_8_1.iloc[:, 2]

pre6=nca18_8_2.iloc[:, 0]
pre7=nca18_8_2.iloc[:, 1]
pre8=nca18_8_2.iloc[:, 2]

pre9=nca18_8_3.iloc[:, 1]
pre10=nca18_8_3.iloc[:, 2]


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


rmse1=get_rmse(label8,pre1)
rmse2=get_rmse(label8,pre2)
rmse3=get_rmse(label8,pre3)
rmse4=get_rmse(label8,pre4)
rmse5=get_rmse(label8,pre5)
rmse6=get_rmse(label8,pre6)
rmse7=get_rmse(label8,pre7)
rmse8=get_rmse(label8,pre8)
rmse9=get_rmse(label8,pre9)
rmse10=get_rmse(label8,pre10)

mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)
mae8=get_mae(label8,pre8)
mae9=get_mae(label8,pre9)
mae10=get_mae(label8,pre10)

ape1 = np.abs((label8 -pre1) / label8)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((label8 -pre2) / label8)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((label8 -pre3) / label8)
mape3 = np.mean(ape3) * 100

ape4= np.abs((label8 -pre4) / label8)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((label8 -pre5) / label8)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((label8 -pre6) / label8)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((label8 -pre7) / label8)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((label8 -pre8) / label8)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((label8 -pre9) / label8)
mape9 = np.mean(ape9) * 100
ape10 = np.abs((label8 -pre10) / label8)
mape10 = np.mean(ape10) * 100

from sklearn.metrics import r2_score

r_squared1 = r2_score(label8,pre1)
r_squared2 = r2_score(label8,pre2)
r_squared3 = r2_score(label8,pre3)
r_squared4 = r2_score(label8,pre4)
r_squared5 = r2_score(label8,pre5)
r_squared6 = r2_score(label8,pre6)
r_squared7 = r2_score(label8,pre7)
r_squared8 = r2_score(label8,pre8)
r_squared9 = r2_score(label8,pre9)
r_squared10 = r2_score(label8,pre10)

rmse_a=(rmse10 + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae10 + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape10 + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared10 + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10

print('Test MAE: %.6f' % mae1)




#45_8_18
'''

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_2.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_3.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_7.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_10.csv')
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/tj8_tj18_11.csv')

label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_45/nca_8_18/act18.csv', header=None)
label8=label8.iloc[:, 0]

pre1=nca18_8.iloc[:, 2]

pre2=nca18_8_1.iloc[:, 0]
pre3=nca18_8_1.iloc[:, 2]

pre4=nca18_8_2.iloc[:, 0]
pre5=nca18_8_2.iloc[:, 1]

pre6=nca18_8_3.iloc[:, 0]
pre7=nca18_8_1.iloc[:, 1]

pre8=nca18_8_4.iloc[:, 0]
pre9=nca18_8_4.iloc[:, 1]
pre10=nca18_8_4.iloc[:, 2]


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


rmse1=get_rmse(label8,pre1)
rmse2=get_rmse(label8,pre2)
rmse3=get_rmse(label8,pre3)
rmse4=get_rmse(label8,pre4)
rmse5=get_rmse(label8,pre5)
rmse6=get_rmse(label8,pre6)
rmse7=get_rmse(label8,pre7)
rmse8=get_rmse(label8,pre8)
rmse9=get_rmse(label8,pre9)
rmse10=get_rmse(label8,pre10)

mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)
mae8=get_mae(label8,pre8)
mae9=get_mae(label8,pre9)
mae10=get_mae(label8,pre10)

ape1 = np.abs((label8 -pre1) / label8)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((label8 -pre2) / label8)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((label8 -pre3) / label8)
mape3 = np.mean(ape3) * 100

ape4= np.abs((label8 -pre4) / label8)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((label8 -pre5) / label8)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((label8 -pre6) / label8)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((label8 -pre7) / label8)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((label8 -pre8) / label8)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((label8 -pre9) / label8)
mape9 = np.mean(ape9) * 100
ape10 = np.abs((label8 -pre10) / label8)
mape10 = np.mean(ape10) * 100

from sklearn.metrics import r2_score

r_squared1 = r2_score(label8,pre1)
r_squared2 = r2_score(label8,pre2)
r_squared3 = r2_score(label8,pre3)
r_squared4 = r2_score(label8,pre4)
r_squared5 = r2_score(label8,pre5)
r_squared6 = r2_score(label8,pre6)
r_squared7 = r2_score(label8,pre7)
r_squared8 = r2_score(label8,pre8)
r_squared9 = r2_score(label8,pre9)
r_squared10 = r2_score(label8,pre10)

rmse_a=(rmse10 + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae10 + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape10 + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared10 + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10

print('Test MAE: %.6f' % mae1)
'''

#35_1_2
'''
nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_10.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_3.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_11.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_8.csv')
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/tj1_tj2_9.csv')

label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_1_2/act2.csv', header=None)
label8=label8.iloc[:, 0]

pre1=nca18_8_1.iloc[:,0]

pre2=nca18_8_4.iloc[:, 0]

pre3=nca18_8_3.iloc[:, 0]

pre4=nca18_8_2.iloc[:, 0]
pre5=nca18_8_2.iloc[:, 1]

pre6=nca18_8_1.iloc[:, 1]
pre7=nca18_8_1.iloc[:, 2]

pre8=nca18_8.iloc[:, 0]
pre9=nca18_8.iloc[:, 1]
pre10=nca18_8.iloc[:, 2]


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


rmse1=get_rmse(label8,pre1)
rmse2=get_rmse(label8,pre2)
rmse3=get_rmse(label8,pre3)
rmse4=get_rmse(label8,pre4)
rmse5=get_rmse(label8,pre5)
rmse6=get_rmse(label8,pre6)
rmse7=get_rmse(label8,pre7)
rmse8=get_rmse(label8,pre8)
rmse9=get_rmse(label8,pre9)
rmse10=get_rmse(label8,pre10)

mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)
mae8=get_mae(label8,pre8)
mae9=get_mae(label8,pre9)
mae10=get_mae(label8,pre10)

ape1 = np.abs((label8 -pre1) / label8)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((label8 -pre2) / label8)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((label8 -pre3) / label8)
mape3 = np.mean(ape3) * 100

ape4= np.abs((label8 -pre4) / label8)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((label8 -pre5) / label8)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((label8 -pre6) / label8)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((label8 -pre7) / label8)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((label8 -pre8) / label8)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((label8 -pre9) / label8)
mape9 = np.mean(ape9) * 100
ape10 = np.abs((label8 -pre10) / label8)
mape10 = np.mean(ape10) * 100

from sklearn.metrics import r2_score

r_squared1 = r2_score(label8,pre1)
r_squared2 = r2_score(label8,pre2)
r_squared3 = r2_score(label8,pre3)
r_squared4 = r2_score(label8,pre4)
r_squared5 = r2_score(label8,pre5)
r_squared6 = r2_score(label8,pre6)
r_squared7 = r2_score(label8,pre7)
r_squared8 = r2_score(label8,pre8)
r_squared9 = r2_score(label8,pre9)
r_squared10 = r2_score(label8,pre10)

rmse_a=(rmse10 + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae10 + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape10 + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared10 + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10

print('Test MAE: %.6f' % mae1)
'''


#35_2_1
'''
nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_7.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_8.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_12.csv')
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_4.csv')
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/tj2_tj1_1.csv')

label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_35/nca_2_1/act1.csv', header=None)
label8=label8.iloc[:, 0]

pre1=nca18_8_5.iloc[:,1]
pre2=nca18_8_5.iloc[:, 2]

pre3=nca18_8_4.iloc[:, 2]

pre4=nca18_8_3.iloc[:, 1]

pre5=nca18_8_2.iloc[:, 1]

pre6=nca18_8_1.iloc[:, 1]
pre7=nca18_8_1.iloc[:, 2]

pre8=nca18_8.iloc[:, 0]
pre9=nca18_8.iloc[:, 1]
pre10=nca18_8.iloc[:, 2]


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


rmse1=get_rmse(label8,pre1)
rmse2=get_rmse(label8,pre2)
rmse3=get_rmse(label8,pre3)
rmse4=get_rmse(label8,pre4)
rmse5=get_rmse(label8,pre5)
rmse6=get_rmse(label8,pre6)
rmse7=get_rmse(label8,pre7)
rmse8=get_rmse(label8,pre8)
rmse9=get_rmse(label8,pre9)
rmse10=get_rmse(label8,pre10)

mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)
mae8=get_mae(label8,pre8)
mae9=get_mae(label8,pre9)
mae10=get_mae(label8,pre10)

ape1 = np.abs((label8 -pre1) / label8)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((label8 -pre2) / label8)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((label8 -pre3) / label8)
mape3 = np.mean(ape3) * 100

ape4= np.abs((label8 -pre4) / label8)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((label8 -pre5) / label8)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((label8 -pre6) / label8)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((label8 -pre7) / label8)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((label8 -pre8) / label8)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((label8 -pre9) / label8)
mape9 = np.mean(ape9) * 100
ape10 = np.abs((label8 -pre10) / label8)
mape10 = np.mean(ape10) * 100

from sklearn.metrics import r2_score

r_squared1 = r2_score(label8,pre1)
r_squared2 = r2_score(label8,pre2)
r_squared3 = r2_score(label8,pre3)
r_squared4 = r2_score(label8,pre4)
r_squared5 = r2_score(label8,pre5)
r_squared6 = r2_score(label8,pre6)
r_squared7 = r2_score(label8,pre7)
r_squared8 = r2_score(label8,pre8)
r_squared9 = r2_score(label8,pre9)
r_squared10 = r2_score(label8,pre10)

rmse_a=(rmse10 + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae10 + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape10 + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared10 + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10

print('Test MAE: %.6f' % mae1)

'''

#25_1_17
'''
nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_13.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_20.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_3.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_4.csv')
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_8.csv')
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_10.csv')
nca18_8_6=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_16.csv')
nca18_8_7=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/tj1_tj17_19.csv')


label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_1_17/act17.csv', header=None)
label8=label8.iloc[:, 0]

pre1=nca18_8.iloc[:,0]
pre2=nca18_8.iloc[:, 2]

pre3=nca18_8_1.iloc[:, 2]
pre4=nca18_8_1.iloc[:, 1]

pre5=nca18_8_2.iloc[:, 0]

pre6=nca18_8_3.iloc[:, 2]

pre7=nca18_8_4.iloc[:, 2]

pre8=nca18_8_5.iloc[:, 2]
pre9=nca18_8_6.iloc[:, 1]
pre10=nca18_8_7.iloc[:, 1]


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


rmse1=get_rmse(label8,pre1)
rmse2=get_rmse(label8,pre2)
rmse3=get_rmse(label8,pre3)
rmse4=get_rmse(label8,pre4)
rmse5=get_rmse(label8,pre5)
rmse6=get_rmse(label8,pre6)
rmse7=get_rmse(label8,pre7)
rmse8=get_rmse(label8,pre8)
rmse9=get_rmse(label8,pre9)
rmse10=get_rmse(label8,pre10)

mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)
mae8=get_mae(label8,pre8)
mae9=get_mae(label8,pre9)
mae10=get_mae(label8,pre10)

ape1 = np.abs((label8 -pre1) / label8)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((label8 -pre2) / label8)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((label8 -pre3) / label8)
mape3 = np.mean(ape3) * 100

ape4= np.abs((label8 -pre4) / label8)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((label8 -pre5) / label8)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((label8 -pre6) / label8)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((label8 -pre7) / label8)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((label8 -pre8) / label8)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((label8 -pre9) / label8)
mape9 = np.mean(ape9) * 100
ape10 = np.abs((label8 -pre10) / label8)
mape10 = np.mean(ape10) * 100

from sklearn.metrics import r2_score

r_squared1 = r2_score(label8,pre1)
r_squared2 = r2_score(label8,pre2)
r_squared3 = r2_score(label8,pre3)
r_squared4 = r2_score(label8,pre4)
r_squared5 = r2_score(label8,pre5)
r_squared6 = r2_score(label8,pre6)
r_squared7 = r2_score(label8,pre7)
r_squared8 = r2_score(label8,pre8)
r_squared9 = r2_score(label8,pre9)
r_squared10 = r2_score(label8,pre10)

rmse_a=(rmse10 + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae10 + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape10 + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared10 + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10

print('Test MAE: %.6f' % mae1)
'''

'''
# 25_17_1
nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_5.csv')
nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_12.csv')
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_1.csv')
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_3.csv')
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_6.csv')
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_8.csv')
nca18_8_6=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/tj17_tj1_9.csv')



label8=pd.read_csv('D:/desktop/DA_GATGRU/NCA/nca_25/nca_17_1/act1.csv', header=None)
label8=label8.iloc[:, 0]

pre1=nca18_8.iloc[:,0]
pre2=nca18_8.iloc[:, 2]

pre3=nca18_8_1.iloc[:, 2]
pre4=nca18_8_1.iloc[:, 1]

pre5=nca18_8_4.iloc[:, 0]

pre6=nca18_8_3.iloc[:, 1]

pre7=nca18_8_5.iloc[:, 0]

pre8=nca18_8_5.iloc[:, 1]
pre9=nca18_8_6.iloc[:, 1]

pre10=nca18_8_2.iloc[:, 0]


def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


rmse1=get_rmse(label8,pre1)
rmse2=get_rmse(label8,pre2)
rmse3=get_rmse(label8,pre3)
rmse4=get_rmse(label8,pre4)
rmse5=get_rmse(label8,pre5)
rmse6=get_rmse(label8,pre6)
rmse7=get_rmse(label8,pre7)
rmse8=get_rmse(label8,pre8)
rmse9=get_rmse(label8,pre9)
rmse10=get_rmse(label8,pre10)

mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)
mae8=get_mae(label8,pre8)
mae9=get_mae(label8,pre9)
mae10=get_mae(label8,pre10)

ape1 = np.abs((label8 -pre1) / label8)
mape1 = np.mean(ape1) * 100

ape2 = np.abs((label8 -pre2) / label8)
mape2 = np.mean(ape2) * 100

ape3 = np.abs((label8 -pre3) / label8)
mape3 = np.mean(ape3) * 100

ape4= np.abs((label8 -pre4) / label8)
mape4 = np.mean(ape4) * 100

ape5 = np.abs((label8 -pre5) / label8)
mape5 = np.mean(ape5) * 100

ape6 = np.abs((label8 -pre6) / label8)
mape6 = np.mean(ape6) * 100

ape7 = np.abs((label8 -pre7) / label8)
mape7 = np.mean(ape7) * 100

ape8 = np.abs((label8 -pre8) / label8)
mape8 = np.mean(ape8) * 100

ape9 = np.abs((label8 -pre9) / label8)
mape9 = np.mean(ape9) * 100
ape10 = np.abs((label8 -pre10) / label8)
mape10 = np.mean(ape10) * 100

from sklearn.metrics import r2_score

r_squared1 = r2_score(label8,pre1)
r_squared2 = r2_score(label8,pre2)
r_squared3 = r2_score(label8,pre3)
r_squared4 = r2_score(label8,pre4)
r_squared5 = r2_score(label8,pre5)
r_squared6 = r2_score(label8,pre6)
r_squared7 = r2_score(label8,pre7)
r_squared8 = r2_score(label8,pre8)
r_squared9 = r2_score(label8,pre9)
r_squared10 = r2_score(label8,pre10)

rmse_a=(rmse10 + rmse1 + rmse2 + rmse3 + rmse4 +rmse5+rmse6+rmse7+rmse8+rmse9) / 10

mae_a=(mae10 + mae1 + mae2 + mae3 + mae4 +mae5+mae6+mae7+mae8+mae9) / 10

mape_a=(mape10 + mape1 + mape2 + mape3 + mape4 +mape5+mape6+mape7+mape8+mape9) / 10

r_squared_a=(r_squared10 + r_squared1 + r_squared2 + r_squared3 + r_squared4 +r_squared5
             + r_squared6 +r_squared7 +r_squared8 +r_squared9) / 10

print('Test MAE: %.6f' % mae1)
'''