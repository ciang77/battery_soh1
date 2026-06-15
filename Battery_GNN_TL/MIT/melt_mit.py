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

graphsagemit=pd.read_csv('D:/desktop/result/TL_NOTL/nasa_graphsage_mit_10.csv')
graphsagepremit=graphsagemit['Prediction']

mitpre4=pd.read_csv('D:/desktop/result/mit_5/0.3_0.7/test_pre_10.csv')
mitpre4=mitpre4['Prediction']

mitsoh2=pd.read_csv('D:/desktop/result/mit_5/0.3_0.7/mitsoh0.3.csv')
mitsoh2=mitsoh2['Discharge_Capacity']

mitsoh5=pd.read_csv('D:/desktop/result/mit/mitsoh5.csv')
mitsoh5=mitsoh5['Discharge_Capacity']
'''
lstm=pd.read_csv('D:/desktop/LSTM-MIT3.csv')
lstm=lstm.iloc[:, 0]

gru=pd.read_csv('D:/desktop/GRU-MIT1.csv')
gru=gru.iloc[:, 0]
'''


plt.figure(figsize=(8, 6))

#line_2, = plt.plot(range(236, 785),gru[236:], '#A55BA4', label='GRU', linewidth=2)
#line_5, = plt.plot(range(236, 785),lstm[236:], '#B5CD51', label='LSTM', linewidth=2)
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





lstm=lstm.tail(549)
label=mitsoh5.tail(549)
gru=gru.tail(549)
graphsagepre=graphsagepremit.tail(549)
tlgnn=mitpre4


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