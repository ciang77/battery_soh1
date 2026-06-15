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


import matplotlib.pyplot as plt
import numpy as np




nca18_8=pd.read_csv('D:/data/alpha/alpha_disscussion.csv')
nca18_8_1=pd.read_csv('D:/data/alpha/alpha_disscussion_1.csv')
nca18_8_2=pd.read_csv('D:/data/alpha/alpha_disscussion_2.csv')
nca18_8_3=pd.read_csv('D:/data/alpha/alpha_disscussion_3.csv')
nca18_8_4=pd.read_csv('D:/data/alpha/alpha_disscussion_4.csv')
nca18_8_5=pd.read_csv('D:/data/alpha/alpha_disscussion_5.csv')
nca18_8_6=pd.read_csv('D:/data/alpha/alpha_disscussion_6.csv')



label8=pd.read_csv('D:/data/alpha/act3.csv', header=None)
label8=label8.iloc[:, 0]


pre1=nca18_8.iloc[:, 0]
pre2=nca18_8_1.iloc[:, 1]
pre3=nca18_8_2.iloc[:, 0]
pre4=nca18_8_3.iloc[:, 1]
pre5=nca18_8_4.iloc[:, 2]
pre6=nca18_8_5.iloc[:, 0]
pre7=nca18_8_6.iloc[:, 0]




def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))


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


mae1=get_mae(label8,pre1)
mae2=get_mae(label8,pre2)
mae3=get_mae(label8,pre3)
mae4=get_mae(label8,pre4)
mae5=get_mae(label8,pre5)
mae6=get_mae(label8,pre6)
mae7=get_mae(label8,pre7)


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





#### mae
plt.figure(figsize=(8, 6))
# 假设您有五组数据
plt.rcParams['font.family'] = 'Times New Roman'

mae_3 = [0.0053,	0.0037,	0.0168	,0.0089	,0.0134,	0.0124,	0.0076]
mae_4 = [0.0062,	0.0048,	0.0171,	0.0104	,0.0139	,0.0133	,0.0089]
mae_5 = [0.0061	,0.0043,	0.0191,	0.0101	,0.0153	,0.0143	,0.0089]
labels = ['0.3', '0.4','0.5','0.6','0.7','0.8','0.9', ]
x = np.arange(len(labels))

plt.plot(labels, mae_3, marker='o', label='MAE', color='#EE6F68', linewidth=2)
plt.plot(labels, mae_4, marker='o', label='RMSE', color='#90CCC4', linewidth=2)
plt.plot(labels, mae_5, marker='o', label='MAPE', color='#BD7694', linewidth=2)

plt.xlabel('Alpha', fontsize=20)
plt.ylabel('Metrics', fontsize=20)
plt.xticks(x, labels)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
#plt.savefig('D:/desktop/NCA_METRICS.svg', dpi=300, bbox_inches='tight')
plt.show()