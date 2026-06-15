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

#############
mitsoh4 = pd.read_csv('D:/desktop/graph/mit4_soh.csv')
mitsoh4 =mitsoh4['Discharge_Capacity']

mitsoh5 = pd.read_csv('D:/desktop/graph/mit5_soh.csv')
mitsoh5 =mitsoh5['Discharge_Capacity']

mitsoh28 = pd.read_csv('D:/desktop/graph/mit28_soh.csv')
mitsoh28 =mitsoh28['Discharge_Capacity']

mitsoh29 = pd.read_csv('D:/desktop/graph/mit29_soh.csv')
mitsoh29 =mitsoh29['Discharge_Capacity']

mit29_28=pd.read_csv('D:/desktop/graph/29_pre_28.csv')
mit29_28=mit29_28['Prediction']

mit29_5=pd.read_csv('D:/desktop/graph/29_pre_5_ts.csv')
mit29_5=mit29_5['Prediction']

mit29_4_5=pd.read_csv('D:/desktop/graph/29_4_pre_5_ts.csv')
mit29_4_5=mit29_4_5['Prediction']
#############

#####
nasasoh5=pd.read_csv('D:/desktop/graph/nasa5_soh.csv')
nasasoh5=nasasoh5['capacity']
nasasoh7=pd.read_csv('D:/desktop/graph/nasa7_soh.csv')
nasasoh7=nasasoh7['capacity']

nasapre=pd.read_csv('D:/desktop/graph/average_series/nasa.csv')
nasapre=nasapre['Prediction']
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

plt.plot(mit29_4_5, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( "SOH Predictions", fontsize = 19)
plt.legend(loc='upper right')
plt.show()

plt.plot(mit29_5, label='Predictions', color='r')
plt.plot(mitsoh5, label='real', color='g')
plt.ylabel('SOH', fontsize = 16)
plt.xlabel('cycle', fontsize = 16)
plt.title( "SOH Predictions", fontsize = 16)
plt.legend(loc='lower left', fontsize = 16)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.tight_layout()
plt.show()
'''
mse = mean_squared_error(nasapre, nasasoh5)
mse1 = mean_squared_error(mit29_5, mitsoh5)

absolute_errors1 = np.abs(nasapre - nasasoh5)
mae1 = np.mean(absolute_errors1)

absolute_errors = np.abs(mit29_5-mitsoh5)
mae = np.mean(absolute_errors)
'''
