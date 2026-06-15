import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pprint
from sklearn.neighbors import LocalOutlierFactor
from scipy.interpolate import CubicSpline
import torch
from keras.models import Model
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import statsmodels.api as sm
import torch.optim as optim

plt.rc('font', family='Times New Roman')

cy15=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#15.csv')
cy16=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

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
plt.plot(soh16, '#EE2928',  label='tj_16')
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
plt.plot(capacity16, '#EE2928',  label='tj_16')
plt.ylabel('Capacity', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower left', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()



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


selected_columns1 = [0, 4]
voltage7 = xj15.iloc[:, selected_columns1]
voltage5 = xj16.iloc[:, selected_columns1]



grouped_data = voltage7.groupby('cycle number')['Ecell/V']
cycles_data = [group.reset_index(drop=True) for _, group in grouped_data]

grouped_data5 = voltage5.groupby('cycle number')['Ecell/V']
cycles_data5 = [group.reset_index(drop=True) for _, group in grouped_data5]


# 寻找合适的电压片段
def find_valid_segments(df, cycle_col='cycle', voltage_col='voltage', lower_bound=3.2, upper_bound=3.5):
    valid_segments = []

    for cycle, group in df.groupby(cycle_col):
        # 找到指定范围内的 voltage
        mask = (group[voltage_col] >= lower_bound) & (group[voltage_col] <= upper_bound)
        segment = group[mask][voltage_col].values

        if (segment[1:] < segment[:-1]).any():
            # 如果存在下降趋势，则去除下降点及其后面的值
            min_index = np.where(segment[1:] < segment[:-1])[0][0]
            segment = segment[:min_index + 1]

        valid_segments.append(segment)

    return valid_segments

lower_bound = 3.5
upper_bound =4

valid_segments7 = find_valid_segments(voltage7, cycle_col='cycle number', voltage_col='Ecell/V', lower_bound=lower_bound,
                                     upper_bound=upper_bound)
valid_segments5 = find_valid_segments(voltage5, cycle_col='cycle number', voltage_col='Ecell/V', lower_bound=lower_bound,
                                     upper_bound=upper_bound)

cy7 =valid_segments7
cy5 =valid_segments5

# 三次样条插值
max_length = max(len(sublist) for sublist in cy7)

aligned_data = np.zeros((len(cy7), max_length))
for i, sublist in enumerate(cy7):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data[i] = cs(np.linspace(0, len(sublist) - 1, max_length))

aligned_data5 = np.zeros((len(cy5), max_length))
for i, sublist in enumerate(cy5):
    cs = CubicSpline(range(len(sublist)), sublist)
    aligned_data5[i] = cs(np.linspace(0, len(sublist) - 1, max_length))


feature15 = np.array(aligned_data)
feature16 = np.array(aligned_data5)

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


### 提取特征

n_inputs = 127
input_layer = Input(shape=(n_inputs,))

e1 = Dense(n_inputs/4, activation="relu")(input_layer)
# 瓶颈层
encoded = Dense(28, activation="relu")(e1)
# decoder
d0 = Dense(n_inputs/4, activation="sigmoid")(encoded)
output = Dense(n_inputs, activation='linear')(d0)

autoencoder = Model(input_layer, output)
encoder = Model(input_layer, encoded)
#autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])
#autoencoder.fit(feature, feature, validation_data=(feature5, feature5), epochs=20, batch_size=25, shuffle=True, verbose=2)


encoded_train = encoder.predict(feature16)
encoded_test = encoder.predict(feature15)


non_zero_columns = np.any(encoded_train, axis=0)
non_zero_columns_indices = np.where(non_zero_columns)[0]
a16 = encoded_train[:, non_zero_columns_indices]

non_zero_columns5 = np.any(encoded_test, axis=0)
non_zero_columns_indices5 = np.where(non_zero_columns5)[0]
a15 = encoded_test[:, non_zero_columns_indices5]


# 筛选特征，
top7 = []
for col_index in range(a16.shape[1]):
    corr = np.corrcoef(a16[:, col_index], soh16)[0, 1]
    top7.append((col_index, corr))
top7.sort(key=lambda x: abs(x[1]), reverse=True)

top77 = [index for index, _ in top7[:2]]
a16 = np.concatenate([a16[:, index][:, np.newaxis] for index in top77], axis=1)


top5 = []
for col_index5 in range(a15.shape[1]):
    corr5 = np.corrcoef(a15[:, col_index5], soh15)[0, 1]
    top5.append((col_index5, corr5))
top5.sort(key=lambda x: abs(x[1]), reverse=True)

top55 = [index for index, _ in top5[:2]]
a15 = np.concatenate([a15[:, index][:, np.newaxis] for index in top55], axis=1)

def outlier_fix(data):
    repaired_data = np.copy(data)

    # 对每一列进行异常点检测和修复
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOF 算法进行异常点检测
        lof = LocalOutlierFactor(n_neighbors=5)
        outliers = lof.fit_predict(col_data.reshape(-1, 1))

        # 获取正常数据点
        col_normal = col_data[outliers != -1]
        x_normal = np.arange(len(col_data))[outliers != -1]

        # 对正常数据点建立三次样条插值函数
        spline = CubicSpline(x_normal, col_normal)

        # 对异常点进行修复
        for i, outlier in enumerate(outliers):
            if outlier == -1:
                repaired_data[i, col] = spline(i)

    return repaired_data

a55= outlier_fix(a15)
def smooth_2d_array(data, frac=0.2):
    """
    对二维数组的每列数据进行平滑处理

    参数:
    data (numpy.ndarray): 二维数组
    frac (float): LOWESS 平滑中使用的数据比例，默认为 0.2

    返回:
    smoothed_data (numpy.ndarray): 平滑后的二维数组
    """

    smoothed_data = np.copy(data)

    # 对每一列进行平滑处理
    for col in range(data.shape[1]):
        col_data = data[:, col]

        # 使用 LOWESS 方法对每列数据进行平滑处理
        ldyj42 = sm.nonparametric.lowess(col_data, np.arange(len(col_data)), frac=frac)
        sdyj42 = pd.DataFrame(ldyj42, index=np.arange(len(col_data)), columns=['Index', 'Smoothed'])
        smoothed_col = sdyj42['Smoothed'].values

        # 将平滑后的数据替换原始数据
        smoothed_data[:, col] = smoothed_col

    return smoothed_data

a15=smooth_2d_array(a15,frac=0.2)
a17=smooth_2d_array(a16,frac=0.2)
'''
plt.figure(figsize=(8, 6))
plt.plot(a15[:, 0], 'r',  label='source_data')
plt.plot(a55[:, 0], 'k',  label='fix_data')
plt.plot(a15[:, 0], 'g',  label='smooth_data')
plt.ylabel('Value', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='lower right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()
'''

####################  标签
soh16 = soh16.values
soh15 = soh15.values

soh16=soh16.reshape(-1, 1)
soh15=soh15.reshape(-1, 1)

soh15= torch.FloatTensor(soh15)
soh16= torch.FloatTensor(soh16)

x_src_o_label=soh16
x_tar_o_label=soh15


#################   特征


dyj15=a15
dyj16=a16

mmd15=dyj15[:300, :]
mmd16=dyj16[:300, :]


scaler = MinMaxScaler()
dyj16 = scaler.fit_transform(dyj16)
dyj15 = scaler.fit_transform(dyj15)
mmd15 = scaler.fit_transform(mmd15)
mmd16=scaler.fit_transform(mmd16)

dyj15 =np.expand_dims(dyj15, axis=-1)
dyj16= np.expand_dims(dyj16, axis=-1)
mmd15= np.expand_dims(mmd15, axis=-1)
mmd16= np.expand_dims(mmd16, axis=-1)

dyj15= torch.FloatTensor(dyj15)
dyj16= torch.FloatTensor(dyj16)
mmd15= torch.FloatTensor(mmd15)
mmd16=torch.FloatTensor(mmd16)


x_src_o=dyj16
x_tar_o=dyj15
x_src_o_mmd=mmd16
x_tar_o_mmd=mmd15

###################

class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.LeakyReLU(inplace=True)
        )
        self.fc2 = nn.Linear(128, output_size)

    def forward(self, x_src, x_tar, x_src_mmd, x_tar_mmd, sigma):
        loss = 0

        # Process x_tar_mmd
        _, (h_tar, _) = self.lstm(x_tar_mmd)
        x_tar1 = self.fc1(h_tar[-1])
        # Process x_src
        _, (h_src, _) = self.lstm(x_src)
        x_src1 = self.fc1(h_src[-1])
        # Process x_tar
        _, (h_tar00, _) = self.lstm(x_tar)
        x_tar01 = self.fc1(h_tar00[-1])
        # Process x_src_mmd
        _, (h_src00, _) = self.lstm(x_src_mmd)
        x_src01 = self.fc1(h_src00[-1])
        # Calculate MMD loss if training
        if self.training:
            loss1 = mmd_loss(x_src01, x_tar1, sigma)
            loss = loss + loss1

        x_src_out = torch.sigmoid(self.fc2(x_src1))
        x_tar_out = torch.sigmoid(self.fc2(x_tar01))

        return x_src_out, x_tar_out, loss

input_size = 1
hidden_size = 256
num_layers = 2
output_size = 1

model = LSTMNet(input_size, hidden_size, num_layers, output_size)



# 计算mmd
def compute_kernel(x, y, sigma):
    x_size = x.size(0)
    y_size = y.size(0)
    dim = x.size(1)
    x = x.unsqueeze(1) # (x_size, 1, dim)
    y = y.unsqueeze(0) # (1, y_size, dim)
    tiled_x = x.expand(x_size, y_size, dim)
    tiled_y = y.expand(x_size, y_size, dim)
    kernel_input = (tiled_x - tiled_y).pow(2).sum(2)/float(dim)
    return torch.exp(-kernel_input/sigma) # (x_size, y_size)
def mmd_loss(x, y, sigma):
    x_kernel = compute_kernel(x, x, sigma)
    y_kernel = compute_kernel(y, y, sigma)
    xy_kernel = compute_kernel(x, y, sigma)
    mmd = x_kernel.mean() + y_kernel.mean() - 2*xy_kernel.mean()
    return mmd

optimizer = optim.Adam(model.parameters(), lr=0.003)

criterion = nn.L1Loss()
#criterion = nn.MSELoss()

sigma = 0.3
lamba=0.5


num_epochs = 150
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    x_src_out, x_tar_out, loss = model(x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd,  sigma)
    label_loss_src = criterion(x_src_out, x_src_o_label)
    total_loss = lamba*loss + label_loss_src
    total_loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss.item()}")


# 评估模型
model.eval()
with torch.no_grad():
    x_src_out, x_tar_out, _ = model(x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd,sigma)


plt.figure(figsize=(8, 6))
plt.plot(x_tar_out, '#EE2928', label='pre')
plt.plot(x_tar_o_label, '#A55BA4', label='target')
plt.plot(x_src_o_label, 'b', label='source')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

import torch
import torch.nn.functional as F


mse = F.mse_loss(x_tar_out, x_tar_o_label)
rmse = torch.sqrt(mse)
rmse_value = rmse.item()
print('Test RMSE: %.3f' % rmse_value)

mae = F.l1_loss(x_tar_out, x_tar_o_label)
mae_value = mae.item()
print('Test MAE: %.3f' % mae_value)

