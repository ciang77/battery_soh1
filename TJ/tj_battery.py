import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pprint
from scipy.interpolate import CubicSpline
plt.rc('font', family='Times New Roman')

cy15=pd.read_csv('D:/desktop/TJbattery/CY45-05_1-#15.csv')
cy16=pd.read_csv('D:/desktop/TJbattery/CY25-05_1-#17.csv')
selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]

result15 = xj15.groupby('cycle number').last().reset_index()
capacity15 = result15.iloc[:, 3]
first_element15 = capacity15.iloc[0]
soh15 = (capacity15 / first_element15)

result16 = xj16.groupby('cycle number').last().reset_index()
capacity16 = result16.iloc[:, 3]
first_element16 = capacity16.iloc[0]
soh16 = (capacity16 / first_element16)


'''
plt.figure(figsize=(8, 6))
plt.plot(soh15, '#A55BA4',  label='tj_15')
plt.plot(soh16, '#EE2928',  label='tj_17')
plt.ylabel('Soh', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower left', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(capacity15, '#A55BA4',  label='tj_15')
plt.plot(capacity16, '#EE2928',  label='tj_17')
plt.ylabel('Capacity', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower left', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()
'''

'''
cycle17 = xj15[xj15['cycle number'] ==77]
current17 = cycle17.iloc[:, 1]
voltage17 = cycle17.iloc[:, 0]

cycle77 = xj15[xj15['cycle number'] ==177]
current77 = cycle77.iloc[:, 1]
voltage77 = cycle77.iloc[:, 0]

cycle137 = xj15[xj15['cycle number'] ==277]
current137 = cycle137.iloc[:, 1]
voltage137 = cycle137.iloc[:, 0]

cycle317 = xj15[xj15['cycle number'] ==377]
current317 = cycle317.iloc[:, 1]
voltage317 = cycle317.iloc[:, 0]

current17 = current17.reset_index(drop=True)
current77 = current77.reset_index(drop=True)
current137 = current137.reset_index(drop=True)
current317 = current317.reset_index(drop=True)

voltage17 = voltage17.reset_index(drop=True)
voltage77 = voltage77.reset_index(drop=True)
voltage137 = voltage137.reset_index(drop=True)
voltage317 = voltage317.reset_index(drop=True)


plt.figure(figsize=(8, 6))
plt.plot(current17, '#6DBD44',label='cycle 77')
plt.plot(current77,'#64C9D4', label='cycle 177')
plt.plot(current137, '#EE2928',label='cycle 277')
plt.plot(current317, '#A55BA4',label='cycle 377')
plt.ylabel('Current', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(voltage17, '#6DBD44',label='cycle 17')
plt.plot(voltage77,'#64C9D4', label='cycle 77')
plt.plot(voltage137, '#EE2928',label='cycle 137')
plt.plot(voltage317, '#A55BA4',label='cycle 317')
plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.legend(loc='lower left', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''
# 训练集15 测试集16
data_array7 = soh15.values
data_array5 = soh16.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)

selected_columns1 = [0, 4]
voltage7 = xj15.iloc[:, selected_columns1]
voltage5 = xj16.iloc[:, selected_columns1]

grouped_data = voltage7.groupby('cycle number')['Ecell/V']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage5.groupby('cycle number')['Ecell/V']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]

max_length = max(len(sublist) for sublist in cycles_data)

aligned_data = np.zeros((len(cycles_data), max_length))
for i, sublist in enumerate(cycles_data):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data5 = np.zeros((len(cycles_data5), max_length))
for i, sublist in enumerate(cycles_data5):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data5[i] = cs(np.linspace(0, len(sublist) - 1, max_length))


feature = np.array(aligned_data)
feature5 = np.array(aligned_data5)

'''
plt.figure(figsize=(8, 6))
for i in range(len(feature)):
    plt.plot(feature[i], label=f'Row {i+1}')

plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i in range(len(feature5)):
    plt.plot(feature5[i], label=f'Row {i+1}')

plt.ylabel('Voltage', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.show()
'''

from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

from keras.models import Model
from keras.layers import Input, Dense
from keras.layers import Input, Conv1D, MaxPooling1D, UpSampling1D
from keras.models import Model

n_inputs = 956
input_layer = Input(shape=(n_inputs,))  # 定义输入维度

e1 = Dense(n_inputs / 2, activation="relu")(input_layer)
e2 = Dense(n_inputs / 4, activation="relu")(e1)
e3 = Dense(n_inputs / 8, activation="relu")(e2)
e4 = Dense(n_inputs / 16, activation="relu")(e3)

# 瓶颈层
encoded = Dense(50, activation="relu")(e4)

# decoder
d0 = Dense(n_inputs / 16, activation="sigmoid")(encoded)
d1 = Dense(n_inputs / 8, activation="sigmoid")(d0)
d2 = Dense(n_inputs / 4, activation="sigmoid")(d1)
decoded = Dense(n_inputs / 2, activation="sigmoid")(d2)
output = Dense(n_inputs, activation='linear')(decoded)

autoencoder = Model(input_layer, output)
encoder = Model(input_layer, encoded)
# autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])
# autoencoder.fit(feature, feature, validation_data=(feature5, feature5), epochs=20, batch_size=25, shuffle=True, verbose=2)


encoded_train = encoder.predict(feature)
encoded_test = encoder.predict(feature5)


non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a7 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a5 = encoded_test[:, non_zero_columns_indices5]


# 筛选特征，
top7 = []
for col_index in range(a7.shape[1]):
    corr = np.corrcoef(a7[:, col_index], soh15)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:3]]
a7 = np.concatenate([a7[:, index][:, np.newaxis] for index in top77], axis=1)


top5 = []
for col_index5 in range(a5.shape[1]):
    corr5 = np.corrcoef(a5[:, col_index5], soh16)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:3]]
a5 = np.concatenate([a5[:, index][:, np.newaxis] for index in top55], axis=1)

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.optimizers import Adam
from keras.layers import Dense, LSTM, SimpleRNN, Dropout

scaler_1 = MinMaxScaler(feature_range=(0,1))
a7=scaler_1.fit_transform(a7)
a5=scaler_1.fit_transform(a5)

train_x =np.expand_dims(a7, axis=-1)
test_x = np.expand_dims(a5, axis=-1)

optimizer = Adam(lr=0.001)

model = Sequential()
model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(loss='mse', optimizer=optimizer)


history = model.fit(train_x, train_y, epochs=70, batch_size=16,  verbose=1,
        shuffle=False)

yhat = model.predict(test_x)

plt.figure(figsize=(8, 6))
plt.plot(yhat, '#EE2928', label='Prediction')
plt.plot(train_y, 'r', label='train')
plt.plot(test_y, '#A55BA4', label='Actual')
plt.ylabel('SOH(%)', fontsize=20)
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