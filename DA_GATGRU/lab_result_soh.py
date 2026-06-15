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





# A1-A2
nca18_8_4=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A2/A1_A2_4.csv')
label2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A2/act2.csv', header=None)
label2=label2.iloc[:, 0]
pre12=nca18_8_4.iloc[:, 0]

# A1-A3
nca18_8_3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre13=nca18_8_3.iloc[:, 2]
label3=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/act3.csv', header=None)
label3=label3.iloc[:, 0]




#A2-A1
#nca18_8_1=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A1/A2_A1_2.csv')
#pre21=nca18_8_1.iloc[:, 2]
label1=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A1/act1.csv', header=None)
label1=label1.iloc[:, 0]

nca18_8=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A1/A3_A1.csv')
pre21=nca18_8.iloc[:, 0]

#A2-A3
#nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A2_A3/A2_A3_12.csv')
#pre23=nca18_8_2.iloc[:, 2]
nca18_8_2=pd.read_csv('D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3_10.csv')
pre23=nca18_8_2.iloc[:, 2]

#A3-A1

nca18_8_6=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A1/A3_A1_7.csv')
pre31=nca18_8_6.iloc[:,0]


#A3-A2
nca18_8_5=pd.read_csv('D:/desktop/DA_GATGRU/lab/A3_A2/A3_A2_9.csv')
pre32=nca18_8_5.iloc[:,2]


plt.figure(figsize=(8, 6))
plt.plot(label2, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre12, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.savefig('D:/desktop/DA_GATGRU/lab/task1.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))
plt.plot(label3, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre13, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.savefig('D:/desktop/DA_GATGRU/lab/task2.svg', dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(8, 6))
plt.plot(label1, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre21, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.savefig('D:/desktop/DA_GATGRU/lab/task3.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(label3, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre23, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.savefig('D:/desktop/DA_GATGRU/lab/task4.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(label1, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre31, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.savefig('D:/desktop/DA_GATGRU/lab/task5.svg', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(label2, '#EE6F68', label='Actual', linewidth=2)
plt.plot(pre32, '#90CCC4', label='DA-GGN', linewidth=2)

plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.savefig('D:/desktop/DA_GATGRU/lab/task6.svg', dpi=300, bbox_inches='tight')
plt.show()


