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

nasasoh51=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.3.csv')
nasasoh51=nasasoh51['capacity']

nasasoh5=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/nasasoh0.7.csv')
nasasoh5=nasasoh5['capacity']
'''
lstm=pd.read_csv('D:/desktop/LSTM-NASA3.csv')
lstm=lstm.iloc[:, 0]

ones1 = pd.Series([1]*9)
lstm = pd.concat([ones1, lstm], ignore_index=True)
'''
graphsage=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_graphsage_1.csv')
graphsagepre=graphsage['Prediction']

soh7=pd.read_csv('D:/desktop/result/nasa/nasa7_soh.csv')
soh7=soh7['capacity']
soh5=pd.read_csv('D:/desktop/result/nasa/nasa5_soh.csv')
soh5=soh5['capacity']
nasapre3=pd.read_csv('D:/desktop/result/nasa/0.3_0.7/test_pre_5.csv')
nasapre3=nasapre3['Prediction']
'''
gru=pd.read_csv('D:/desktop/GRU-NASA2.csv')
gru=gru.iloc[:, 0]

ones = pd.Series([1]*9)
gru = pd.concat([ones, gru], ignore_index=True)
'''
plt.figure(figsize=(8, 6))
combined_data1 = nasasoh51.append(nasapre3)
#line_2, = plt.plot(range(49, 168),gru[49:], '#A55BA4', label='GRU', linewidth=2)
#line_5, = plt.plot(range(49, 168),lstm[49:], '#B5CD51', label='LSTM', linewidth=2)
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
plt.savefig('D:/desktop/melt-nasa.svg', dpi=300, bbox_inches='tight')
plt.show()

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

def calculate_mape(actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    ape = np.abs((actual - predicted) / actual)
    mape = np.mean(ape) * 100
    return mape

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))
from sklearn.metrics import r2_score





lstm=lstm.tail(117)
label=nasasoh5
gru=gru.tail(117)
graphsagepre=graphsagepre.tail(117)
tlgnn=nasapre3


rmse1=get_rmse(label,graphsagepre)
mae1=get_mae(label,graphsagepre)
mape1 = calculate_mape(label, graphsagepre)
print("MAPE:", mape1)
r_squared1 = r2_score(label,graphsagepre)

rmse2=get_rmse(label,lstm)
mae2=get_mae(label,lstm)
mape2 = calculate_mape(label, lstm)
print("MAPE:", mape2)
r_squared2 = r2_score(label,lstm)

rmse3=get_rmse(label,gru)
mae3=get_mae(label,gru)
mape3 = calculate_mape(label, gru)
print("MAPE:", mape3)
r_squared3 = r2_score(label,gru)

rmse4=get_rmse(label,tlgnn)
mae4=get_mae(label,tlgnn)
mape4 = calculate_mape(label, tlgnn)
print("MAPE:", mape4)
r_squared4 = r2_score(label,tlgnn)



from sklearn.metrics import r2_score