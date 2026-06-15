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
mitsoh5=pd.read_csv('D:/desktop/result/mit/mitsoh5.csv')
mitsoh5=mitsoh5['Discharge_Capacity']

mitsoh28=pd.read_csv('D:/desktop/result/mit/mitsoh28.csv')
mitsoh28=mitsoh28['Discharge_Capacity']

mitsoh34=pd.read_csv('D:/desktop/result/mit/mitsoh34.csv')
mitsoh34=mitsoh34['Discharge_Capacity']

mitsoh42=pd.read_csv('D:/desktop/result/mit/mitsoh42.csv')
mitsoh42=mitsoh42['Discharge_Capacity']



plt.rc('font', family='Times New Roman')
plt.figure(figsize=(8, 6))
plt.plot( mitsoh5, '#6DBD44',  label='CH5', linewidth=2)
plt.plot( mitsoh34, '#64C9D4',  label='CH34', linewidth=2)
plt.plot( mitsoh42, '#EE2928',  label='CH42', linewidth=2)
plt.plot( mitsoh28, '#A55BA4',  label='CH28', linewidth=2)

plt.ylabel('SOH', fontsize = 20)
plt.xlabel('Cycle', fontsize = 20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/mit_soh.svg', dpi=300, bbox_inches='tight')
plt.show()