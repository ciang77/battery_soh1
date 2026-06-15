import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
channel2=pd.read_csv('D:/desktop/lab_data/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
channel4=pd.read_csv('D:/desktop/lab_data/ch4.csv', encoding='gbk')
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
soh1 = (capacity1 / first_element1)*100

cap3=channel1[channel1['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh3 = (capacity3 / first_element3)*100


cap6=channel7[channel7['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(353)
first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)*100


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
dyj1= last_v1.iloc[:-1,1]
dyj1=(dyj1 - dyj1.min()) / (dyj1.max() -dyj1.min())


last_v2 = v2.groupby('循环号').last().reset_index()
dyj3= last_v2.iloc[:-1,1]
dyj3=(dyj3 - dyj3.min()) / (dyj3.max() -dyj3.min())

last_v3 = v3.groupby('循环号').last().reset_index()
dyj6= last_v3.iloc[:-1,1]
dyj6=(dyj6 - dyj6.min()) / (dyj6.max() -dyj6.min())

last_v4 = v4.groupby('循环号').last().reset_index()
dyj8= last_v4.iloc[:-1,1]
dyj8=(dyj8 - dyj8.min()) / (dyj8.max() -dyj8.min())

pearson_corr1 = dyj1.corr(soh1)
print("等压降时间1：", pearson_corr1)

pearson_corr3 = dyj3.corr(soh3)
print("等压降时间3：", pearson_corr3)

pearson_corr6 = dyj1.corr(soh6)
print("等压降时间6：", pearson_corr6)

pearson_corr8 = dyj1.corr(soh8)
print("等压降时间8：", pearson_corr8)

train =dyj8.values
train_label=soh8.values

test = dyj6.values
test_label=soh6.values

from keras.models import Sequential
from keras.layers import Dense, LSTM, SimpleRNN, Dropout
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam


# 确保全是浮点数
train_x = np.expand_dims(train.astype(np.float32), axis=-1)
train_y = np.expand_dims(train_label.astype(np.float32), axis=-1)

test_x = np.expand_dims(test.astype(np.float32), axis=-1)
test_y = np.expand_dims(test_label.astype(np.float32), axis=-1)

# 打印确认
print(train_x.dtype, train_x.shape)
print(train_y.dtype, train_y.shape)

train_x = np.expand_dims(train_x, axis=1)
test_x = np.expand_dims(test_x, axis=1)
#
#
# optimizer = Adam(learning_rate=0.0005)
# model = Sequential()
# model.add(LSTM(128, return_sequences=False, input_shape=(train_x.shape[1], train_x.shape[2])))
# # model.add(Bidirectional(LSTM(128, return_sequences=False), input_shape=(train_x.shape[1], train_x.shape[2])))
# model.add(Dense(32, activation='relu'))
# # model.add(Dense(32, activation='relu'))
# model.add(Dense(1,activation='linear'))
# model.compile(loss='mse', optimizer=optimizer)
# history = model.fit(train_x, train_y, epochs=90, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle=False)
# yhat = model.predict(test_x)*100

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam


# =====================
# 全局参数
# =====================
WINDOW = 20          # 时间窗长度
SOH_THRESHOLD = 0.8  # 失效阈值
EPOCHS = 90
BATCH_SIZE = 16
LR = 0.0005

def build_sequence(features, labels, window):
    X, y = [], []
    for i in range(len(features) - window):
        X.append(features[i:i + window])
        y.append(labels[i + window])
    return np.array(X), np.array(y)


# =====================
# 训练数据（SOH）
# =====================
train_x_seq, train_y_seq = build_sequence(
    dyj8.values,
    soh8.values,
    WINDOW
)

test_x_seq, test_y_seq = build_sequence(
    dyj6.values,
    soh6.values,
    WINDOW
)

# 转 float32
train_x_seq = train_x_seq.astype(np.float32)
train_y_seq = train_y_seq.astype(np.float32)
test_x_seq  = test_x_seq.astype(np.float32)
test_y_seq  = test_y_seq.astype(np.float32)

# 增加通道维度
train_x_seq = np.expand_dims(train_x_seq, axis=-1)
test_x_seq  = np.expand_dims(test_x_seq, axis=-1)

print("Train X:", train_x_seq.shape)
print("Train y:", train_y_seq.shape)


model = Sequential()
model.add(
    LSTM(
        128,
        return_sequences=False,
        input_shape=(WINDOW, train_x_seq.shape[2])
    )
)
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='linear'))

optimizer = Adam(learning_rate=LR)
model.compile(loss='mse', optimizer=optimizer)

history = model.fit(
    train_x_seq,
    train_y_seq,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(test_x_seq, test_y_seq),
    shuffle=False,
    verbose=1
)


def predict_rul_recursive(
    model,
    feature_array,
    soh_array,
    start_cycle,
    window,
    threshold=0.8
):
    """
    model         : 训练好的 SOH 模型
    feature_array : 测试电池特征（dyj6.values）
    soh_array     : 测试电池真实 SOH（仅用于算真实 RUL）
    start_cycle   : 预测起点（如 50）
    """

    # 构造初始输入窗口（只用历史）
    input_window = feature_array[start_cycle - window:start_cycle]
    input_window = input_window.astype(np.float32)
    input_window = np.expand_dims(input_window, axis=(0, -1))

    soh_preds = []
    step = 0

    while True:
        soh_next = model.predict(input_window, verbose=0)[0, 0]
        soh_preds.append(soh_next)

        if soh_next <= threshold:
            break

        # 如果已经超出真实数据长度，则停止
        if start_cycle + step >= len(feature_array):
            break

        # 构造下一步输入（窗口右移）
        next_feature = feature_array[start_cycle + step]
        next_feature = np.array(next_feature, dtype=np.float32)

        input_window = np.roll(input_window, -1, axis=1)

        input_window[0, -1, :] = next_feature

        step += 1

    RUL_pred = len(soh_preds)

    # 真实 RUL（只用于评价）
    EOL_true = np.where(soh_array <= threshold)[0][0]
    RUL_true = EOL_true - start_cycle

    return RUL_pred, RUL_true, soh_preds


START_CYCLE = 50

RUL_pred, RUL_true, soh_future = predict_rul_recursive(
    model,
    dyj6.values,
    soh6.values,
    START_CYCLE,
    WINDOW,
    SOH_THRESHOLD
)


import matplotlib.pyplot as plt
import numpy as np

# =====================
# 已有变量（来自你前面的代码）
# =====================
# START_CYCLE : 预测起点（如 50）
# soh_future  : 递归外推得到的未来 SOH（list 或 ndarray）
# soh6        : 测试电池真实 SOH（Series 或 ndarray）
# SOH_THRESHOLD = 0.8

soh_future = np.array(soh_future)
soh_true = soh6.values

# 横轴
true_cycles = np.arange(len(soh_true))
pred_cycles = np.arange(
    START_CYCLE + 1,
    START_CYCLE + 1 + len(soh_future)
)

plt.figure(figsize=(8, 5))

# 真实 SOH
plt.plot(true_cycles, soh_true, label='True SOH')

# 预测 SOH（递归）
plt.plot(
    pred_cycles,
    soh_future,
    linestyle='--',
    label='Predicted SOH (Recursive)'
)

# 失效阈值
plt.axhline(
    SOH_THRESHOLD,
    linestyle=':',
    label='Failure Threshold (80%)'
)

# 预测起点
plt.axvline(
    START_CYCLE,
    linestyle='-.',
    label='Prediction Start'
)

plt.xlabel('Cycle Index')
plt.ylabel('SOH')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"预测 RUL: {RUL_pred}")
print(f"真实 RUL: {RUL_true}")
print(f"RUL 误差: {RUL_pred - RUL_true}")
