import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import dgl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt
import dgl.nn as dglnn
import dgl.function as fn
from sklearn.preprocessing import MinMaxScaler
import dgl
import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
from sklearn.neighbors import LocalOutlierFactor
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import dgl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, pairwise_distances
from math import sqrt
import dgl.nn as dglnn
import dgl.function as fn
from sklearn.preprocessing import MinMaxScaler
import dgl
import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
import os
from random import seed
from sklearn.metrics import r2_score
import numpy as np
import numpy as np
from scipy.interpolate import interp1d
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam
from scipy.interpolate import CubicSpline
from tensorflow.python.keras import Input
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from keras.models import Model
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
plt.rc('font', family='Times New Roman')

df34 = pd.read_csv('D:/desktop/result/source/ch34.csv')
df42 = pd.read_csv('D:/desktop/result/source/ch42.csv')
df28 = pd.read_csv('D:/desktop/result/source/ch28.csv')
df5 = pd.read_csv('D:/desktop/result/source/ch5.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]
df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1284)]
df28 = df28[(df28['Cycle_Index'] != 0) & (df28['Cycle_Index'] != 1146)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]


result28 = df28.groupby('Cycle_Index').last().reset_index()
result34 = df34.groupby('Cycle_Index').last().reset_index()
result42 = df42.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)


capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)

capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)

capacity28 = result28.iloc[:, 9]
first_element28 = capacity28.iloc[0]
soh28 = (capacity28 / first_element28)
#soh34.to_csv('D:/desktop/mitsoh34.csv', index=False)
#soh42.to_csv('D:/desktop/mitsoh42.csv', index=False)

'''
plt.plot(capacity5, label='ch34', color='g')
plt.plot(capacity42, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()

plt.plot(soh5, label='ch34', color='g')
plt.plot(soh42, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()
'''
# 等压降时间
discharge5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]
discharge42 = df42[(df42['Discharge_Capacity'] >= 0.0001)]
discharge34 = df34[(df34['Discharge_Capacity'] >= 0.0001)]
discharge28 = df28[(df28['Discharge_Capacity'] >= 0.0001)]
v28 = discharge28[(discharge28['Voltage'] > 2.39999) & (discharge28['Voltage'] < 3.520)]
v34 = discharge34[(discharge34['Voltage'] > 2.3999) & (discharge34['Voltage'] < 3.520)]
v42 = discharge42[(discharge42['Voltage'] > 2.3999) & (discharge42['Voltage'] < 3.520)]
v5 = discharge5[(discharge5['Voltage'] > 2.3999) & (discharge5['Voltage'] < 3.520)]

first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 2]
first_v28 = v28.groupby('Cycle_Index').first().reset_index()
first_vt28 = first_v28.iloc[:, 2]
first_v34 = v34.groupby('Cycle_Index').first().reset_index()
first_vt34 = first_v34.iloc[:, 2]
first_v42 = v42.groupby('Cycle_Index').first().reset_index()
first_vt42 = first_v42.iloc[:, 2]

last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 2]
last_v28 = v28.groupby('Cycle_Index').last().reset_index()
last_vt28 = last_v28.iloc[:, 2]
last_v34 = v34.groupby('Cycle_Index').last().reset_index()
last_vt34 = last_v34.iloc[:, 2]
last_v42 = v42.groupby('Cycle_Index').last().reset_index()
last_vt42 = last_v42.iloc[:, 2]

dyj28 = last_vt28 - first_vt28
dyj34 = last_vt34 - first_vt34
dyj42 = last_vt42 - first_vt42
dyj5 = last_vt5 - first_vt5

ldyj5 = sm.nonparametric.lowess(dyj5.values, dyj5.index.values, frac=0.2)
sdyj5= pd.DataFrame(ldyj5, index=dyj5.index, columns=['Index', 'Smoothed'])
dyj5=sdyj5.iloc[:, 1]

ldyj28 = sm.nonparametric.lowess(dyj28.values, dyj28.index.values, frac=0.2)
sdyj28 = pd.DataFrame(ldyj28, index=dyj28.index, columns=['Index', 'Smoothed'])
dyj28=sdyj28.iloc[:, 1]

ldyj42 = sm.nonparametric.lowess(dyj42.values, dyj42.index.values, frac=0.2)
sdyj42= pd.DataFrame(ldyj42, index=dyj42.index, columns=['Index', 'Smoothed'])
dyj42=sdyj42.iloc[:, 1]

ldyj34 = sm.nonparametric.lowess(dyj34.values, dyj34.index.values, frac=0.2)
sdyj34 = pd.DataFrame(ldyj34, index=dyj34.index, columns=['Index', 'Smoothed'])
dyj34=sdyj34.iloc[:, 1]
'''
plt.plot(dyj5, label='ch5', color='g')
plt.plot(dyj34, label='ch34', color='k')
plt.plot(dyj28, label='ch28', color='b')
plt.plot(dyj42, label='ch42', color='r')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''



from sklearn.preprocessing import MinMaxScaler
scaler_1 = MinMaxScaler()


dyj5=dyj5.values.reshape(-1, 1)
dyj42=dyj42.values.reshape(-1, 1)

a5=scaler_1.fit_transform(dyj5)
a42=scaler_1.fit_transform(dyj42)


train_x =np.expand_dims(a42, axis=-1)
test_x = np.expand_dims(a5, axis=-1)

data_array7 = soh42.values
data_array5= soh5.values
train_y=data_array7.reshape(-1, 1)
test_y=data_array5.reshape(-1, 1)


optimizer = Adam(lr=0.006)
from keras.layers import GRU

# 创建 GRU 模型实例
model = Sequential()
model.add(GRU(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=100, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle=False)

# 其余部分保持不变

yhat = model.predict(test_x)

plt.figure(figsize=(8, 6))
plt.plot(yhat, '#EE2928', label='Prediction')
plt.plot(test_y, '#A55BA4', label='Actual')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

df1 = pd.DataFrame(yhat)
df1.to_csv('D:/desktop/GRU-MIT1.csv', index=False)

from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(test_y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_y, yhat)
print('Test MAE: %.3f' % mae)

