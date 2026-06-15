from keras.models import Sequential
import numpy as np
import pandas as pd

from tensorflow.keras.optimizers import Adam

from keras.layers import Dense

import matplotlib.pyplot as plt

plt.rc('font', family='Times New Roman')


df42 = pd.read_csv('D:/desktop/CH42.csv')

df5 = pd.read_csv('D:/desktop/CH5.csv')


df42 = df42[(df42['Cycle_Index'] != 0) & (df42['Cycle_Index'] != 1284)]

df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]



result42 = df42.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)



capacity42 = result42.iloc[:, 9]
first_element42 = capacity42.iloc[0]
soh42 = (capacity42 / first_element42)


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


v42 = discharge42[(discharge42['Voltage'] > 2.3999) & (discharge42['Voltage'] < 3.520)]
v5 = discharge5[(discharge5['Voltage'] > 2.3999) & (discharge5['Voltage'] < 3.520)]

first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 2]

first_v42 = v42.groupby('Cycle_Index').first().reset_index()
first_vt42 = first_v42.iloc[:, 2]

last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 2]

last_v42 = v42.groupby('Cycle_Index').last().reset_index()
last_vt42 = last_v42.iloc[:, 2]


dyj42 = last_vt42 - first_vt42
dyj5 = last_vt5 - first_vt5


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


optimizer = Adam(lr=0.001)
from keras.layers import GRU

# 创建 GRU 模型实例
model = Sequential()
model.add(GRU(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=80, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle=False)



yhat = model.predict(test_x)

plt.figure(figsize=(8, 6))
plt.plot(yhat, '#EE2928', label='Prediction')
plt.plot(test_y, '#A55BA4', label='Actual')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()


from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(test_y, yhat))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(test_y, yhat)
print('Test MAE: %.3f' % mae)

