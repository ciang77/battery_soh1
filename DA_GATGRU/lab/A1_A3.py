import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
# channel2=pd.read_csv('D:/desktop/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
# channel4=pd.read_csv('D:/desktop/ch4.csv', encoding='gbk')
# channel5=pd.read_csv('D:/desktop/ch5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab_data/ch6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab_data/ch8.csv', encoding='gbk')


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)


cap6=channel7[channel7['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(353)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)
import pandas as pd
pd.set_option('display.max_rows', None)

print(soh6)



cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh8 = (capacity8 / first_element8)

selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]
cvt3 = cap6.iloc[:, selected_columns]
cvt4 = cap8.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]
v3= cvt3[(cvt3['电流(A)'] > 0)]
v4= cvt4[ (cvt4['电流(A)'] > 0)]


def time_to_seconds(time_str):
    hours, minutes, seconds = map(int, time_str.split(':'))
    return hours * 3600 + minutes * 60 + seconds

# 获取第三列 (time列)
time_column = v1.iloc[:, 1]
seconds_column = time_column.apply(time_to_seconds)
v1.iloc[:, 1] = seconds_column

time_column2 = v2.iloc[:, 1]
seconds_column2 = time_column2.apply(time_to_seconds)
v2.iloc[:, 1] = seconds_column2

time_column3 = v3.iloc[:, 1]
seconds_column3 = time_column3.apply(time_to_seconds)
v3.iloc[:, 1] = seconds_column3

time_column4 = v4.iloc[:, 1]
seconds_column4 = time_column4.apply(time_to_seconds)
v4.iloc[:, 1] = seconds_column4



last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:-1,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:-1,1]

last_v3 = v3.groupby('循环号').last().reset_index()
last_vt3= last_v3.iloc[:-1,1]

last_v4 = v4.groupby('循环号').last().reset_index()
last_vt4= last_v4.iloc[:-1,1]
'''
plt.figure(figsize=(8, 6))
plt.plot(last_vt1, '#6DBD44', label='A1', linewidth=2)
plt.plot(last_vt2, '#64C9D4', label='A3', linewidth=2)
plt.plot(last_vt3, '#EE2928', label='A6', linewidth=2)
plt.plot(last_vt4, '#A55BA4', label='A8', linewidth=2)

plt.ylabel('dyj', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''
pearson_corr = last_vt4.corr(soh8)
print("等压降时间：", pearson_corr)




import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# ====================================
# 1. 准备训练集（A8）
# ====================================
train_features = last_vt4.values.astype(np.float32).reshape(-1, 1)
train_labels = soh8.values.astype(np.float32).reshape(-1, 1)

# ====================================
# 2. 准备测试集（A6）
# ====================================
test_features = last_vt3.values.astype(np.float32).reshape(-1, 1)
test_labels = soh6.values.astype(np.float32).reshape(-1, 1)

# ====================================
# 3. 特征归一化 (训练集统计量)
# ====================================
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

train_features_scaled = scaler_x.fit_transform(train_features)
train_labels_scaled = scaler_y.fit_transform(train_labels)

test_features_scaled = scaler_x.transform(test_features)
test_labels_scaled = scaler_y.transform(test_labels)

# ====================================
# 4. 整个序列作为单个样本
# ====================================
X_train = train_features_scaled[np.newaxis, :, :]  # shape -> [1, seq_len, 1]
y_train = train_labels_scaled[np.newaxis, :, :]    # shape -> [1, seq_len, 1]

X_test = test_features_scaled[np.newaxis, :, :]
y_test = test_labels_scaled[np.newaxis, :, :]

print("X_train shape:", X_train.shape)  # (1, seq_len, 1)
print("y_train shape:", y_train.shape)

# ====================================
# 5. 构建 LSTM 模型
# ====================================
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(32, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# ====================================
# 6. 训练模型
# ====================================
model.fit(X_train, y_train, epochs=200, batch_size=1, verbose=1)

# ====================================
# 7. 跨电池预测
# ====================================
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))

# ====================================
# 8. 可视化
# ====================================
plt.figure(figsize=(8,6))
plt.plot(np.arange(len(test_labels)), test_labels, label='True SOH (A6)')
plt.plot(np.arange(len(y_pred)), y_pred, label='Predicted SOH (A6)')
plt.xlabel('Cycle')
plt.ylabel('SOH')
plt.legend()
plt.show()

