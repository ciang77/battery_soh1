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


optimizer = Adam(learning_rate=0.0005)
model = Sequential()
model.add(LSTM(128, return_sequences=False, input_shape=(train_x.shape[1], train_x.shape[2])))
# model.add(Bidirectional(LSTM(128, return_sequences=False), input_shape=(train_x.shape[1], train_x.shape[2])))
model.add(Dense(32, activation='relu'))
# model.add(Dense(32, activation='relu'))
model.add(Dense(1,activation='linear'))
model.compile(loss='mse', optimizer=optimizer)
history = model.fit(train_x, train_y, epochs=90, batch_size=16, validation_data=(test_x, test_y), verbose=1, shuffle=False)
yhat = model.predict(test_x)*100

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import font_manager
import os

# ==========================================
# 1. 全局样式配置
# ==========================================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],  # 英文/数字字体
    "mathtext.fontset": 'stix',  # 公式字体
    "axes.unicode_minus": False,  # 负号修正
    "xtick.labelsize": 20,  # 刻度字号
    "ytick.labelsize": 20,
}
rcParams.update(config)

# 中文字体加载
zh_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc", size=20)

# ==========================================
# 2. 绘图风格参数
# ==========================================
style_cfg = {
    'act_color': '#00429d',  # 真实值颜色 (深蓝)
    'pre_color': '#d62728',  # 预测值颜色 (砖红)
    'marker_size': 8,  # 标记大小
    'line_width': 2,  # 线宽
}


def plot_soh_thesis(y_true, y_pred, save_path=None):
    plt.figure(figsize=(8, 6))

    # --- 动态计算标记间隔 ---
    # 保证每张图上大约只有 12 个标记，避免密集堆叠
    total_len = len(y_true)
    target_markers = 12
    dynamic_interval = max(1, total_len // target_markers)

    # --- 绘制真实值 ---
    plt.plot(y_true,
             color=style_cfg['act_color'],
             linestyle='-',
             linewidth=style_cfg['line_width'],
             label='真实值',
             marker='o',
             markevery=dynamic_interval,
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=5)

    # --- 绘制预测值 ---
    plt.plot(y_pred,
             color=style_cfg['pre_color'],
             linestyle='--',
             linewidth=style_cfg['line_width'],
             label='预测值',
             marker='^',
             markevery=dynamic_interval,
             markersize=style_cfg['marker_size'],
             markerfacecolor='white',
             markeredgewidth=1.5,
             zorder=6)

    # --- 美化细节 ---
    plt.grid(True, which='major', linestyle='--', alpha=0.4, color='#808080')

    # 标签 (带单位，符合工程论文规范)
    plt.ylabel('SOH (%)', fontsize=20)
    plt.xlabel('循环次数 (次)', fontproperties=zh_font)
    from matplotlib.ticker import MaxNLocator
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tick_params(axis='both', which='major', direction='in', width=1, length=5)

    # --- 图例设置 ---
    plt.legend(loc='lower left',
               prop=zh_font,
               frameon=True,
               facecolor='white',
               framealpha=1.0,
               edgecolor='black',
               handlelength=2)

    plt.tight_layout()

    # --- 保存 ---
    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.show()

plot_soh_thesis(soh6, yhat, save_path='D:/desktop/毕业论文图集/Lab/rewu3.svg')

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))

def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))
yhat = yhat.squeeze()

rmse1=get_rmse(soh6,yhat)

mae1=get_mae(soh6,yhat)
ape1 = np.abs((soh6 -yhat) / soh6)

mape1 = np.mean(ape1) * 100
from sklearn.metrics import r2_score

r_squared1 = r2_score(soh6,yhat)


print('Test MAE: %.6f' % mae1)
print('Test MAPE: %.6f' % mape1)
print('Test RMSE: %.6f' % rmse1)
print('Test R2: %.6f' % r_squared1)
