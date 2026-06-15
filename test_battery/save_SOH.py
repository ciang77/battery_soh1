
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 只显示错误，不显示INFO和WARNING
plt.rcParams['font.family'] = 'Times New Roman'


import os

# 获取当前脚本所在目录
base_dir = os.path.dirname(os.path.abspath(__file__))

# 拼接数据文件的绝对路径
# 训练集ch1  测试集 ch3
csv_path1 = os.path.join(base_dir, 'battery_data', 'ch1.csv')
csv_path3 = os.path.join(base_dir, 'battery_data', 'ch5.csv')

channel1 = pd.read_csv(csv_path1, encoding='gbk')
channel3 = pd.read_csv(csv_path3, encoding='gbk')

# 去掉所有属于最后一个循环编号的行
last_cycle1 = channel1['循环号'].iloc[-1]
channel1 = channel1[channel1['循环号'] != last_cycle1]

last_cycle3 = channel3['循环号'].iloc[-1]
channel3 = channel3[channel3['循环号'] != last_cycle3]


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]

first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]

first_element3 = capacity3.iloc[0]
soh2 = (capacity3 / first_element3)



selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]


# 时间转换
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




last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:,1]


def min_max_normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr

dyj1=min_max_normalize(last_vt1)
dyj2=min_max_normalize(last_vt2)

pearson_corr = dyj1.corr(soh1)
print("等压降时间1：", pearson_corr)

train =dyj1.values
train_label=soh1.values

test = dyj2.values
test_label=soh2.values

train_x =np.expand_dims(train, axis=-1)
train_x =np.expand_dims(train_x, axis=-1)

test_x = np.expand_dims(test, axis=-1)
test_x = np.expand_dims(test_x, axis=-1)

train_y=np.expand_dims(train_label, axis=-1)
test_y=np.expand_dims(test_label, axis=-1)

train_x = np.array(train_x, dtype=np.float32)
train_y = np.array(train_y, dtype=np.float32)
test_x = np.array(test_x, dtype=np.float32)




from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model


model_path = 'predict_model.keras'

if os.path.exists(model_path):
    print("检测到已保存模型，正在加载...")
    model = load_model(model_path)
else:
    print("未检测到模型，开始训练...")
    model = Sequential()
    model.add(LSTM(64, input_shape=(train_x.shape[1], train_x.shape[2])))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))
    model.fit(train_x, train_y, epochs=80, batch_size=16, shuffle=False, verbose=1)
    model.save(model_path)
    print("模型已保存为 predict_model1.keras")


yhat = model.predict(test_x)  # shape = (样本数, 5)

np.savetxt('soh_output.csv', yhat, delimiter=',', fmt='%.4f', header='SOH', comments='')

plt.figure(figsize=(8, 6))
plt.plot(test_y, '#64C9D4', label='Actual')
plt.plot(yhat, '#EE2928', label='Prediction')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle ', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()


print("hello python")

