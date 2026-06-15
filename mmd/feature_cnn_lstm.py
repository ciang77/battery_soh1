import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pprint
from scipy.interpolate import CubicSpline
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import numpy as np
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

xgboost=pd.read_csv('D:/desktop/mmd_test/xgboost_pre.csv')
lstm=pd.read_csv('D:/desktop/mmd_test/lstm_pre.csv')
lstm1=pd.read_csv('D:/desktop/mmd_test/lstm_pre1.csv')
lstm2=pd.read_csv('D:/desktop/mmd_test/lstm_pre2.csv')
'''
plt.figure(figsize=(8, 6))
plt.plot(soh15, '#A55BA4',  label='target')
plt.plot(soh16, '#EE2928',  label='source')
plt.plot(xgboost, 'b',  label='xgboost')
plt.plot(lstm1, 'k',  label='lstm')
plt.ylabel('Soh', fontsize = 30)
plt.xlabel('Sampling Point', fontsize = 30)
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tight_layout()
plt.legend(loc='upper right', fontsize = 25,framealpha=0,handlelength=1, handleheight=1)
plt.show()
'''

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


dyj15=feature
dyj16=feature5

mmd15=dyj15[:200, :]
mmd16=dyj16[:200, :]


scaler = MinMaxScaler()
dyj16 = scaler.fit_transform(dyj16)
dyj15 = scaler.fit_transform(dyj15)
mmd15 = scaler.fit_transform(mmd15)
mmd16=scaler.fit_transform(mmd16)

dyj15 =np.expand_dims(dyj15, axis=1)
dyj16= np.expand_dims(dyj16, axis=1)
mmd15= np.expand_dims(mmd15, axis=1)
mmd16= np.expand_dims(mmd16, axis=1)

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

        # 添加三层的CNN，确保第一个卷积层的输入通道数与数据通道数匹配
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=64, kernel_size=3, padding=1),  # 调整输出通道数
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels=64, out_channels=10, kernel_size=3, padding=1),  # 调整输出通道数
            nn.ReLU(inplace=True),
        )

        # LSTM 层，根据第二个卷积层的输出通道数设置输入大小
        self.lstm = nn.LSTM(input_size=10, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)

        # 全连接层，可以根据需要调整隐藏单元数量
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LeakyReLU(inplace=True)
        )
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x_src, x_tar, x_src_mmd, x_tar_mmd, sigma):
        loss = 0

        # 通过 CNN 处理输入
        x_src = self.cnn(x_src.transpose(1, 2)).transpose(1, 2)
        x_tar = self.cnn(x_tar.transpose(1, 2)).transpose(1, 2)
        x_src_mmd = self.cnn(x_src_mmd.transpose(1, 2)).transpose(1, 2)
        x_tar_mmd = self.cnn(x_tar_mmd.transpose(1, 2)).transpose(1, 2)

        # 处理 x_src, 处理 x_tar
        _, (h_src, _) = self.lstm(x_src)
        x_src1 = self.fc1(h_src[-1])
        _, (h_tar00, _) = self.lstm(x_tar)
        x_tar01 = self.fc1(h_tar00[-1])

        # 处理 x_src_mmd, 处理 x_tar_mmd, 保留 LSTM 输出计算 MMD
        _, (h_src00, _) = self.lstm(x_src_mmd)
        x_src01 = self.fc1(h_src00[-1])
        _, (h_tar, _) = self.lstm(x_tar_mmd)
        x_tar1 = self.fc1(h_tar[-1])

        # 如果在训练中，则计算 MMD 损失
        if self.training:
            x_src_mmd_flat = x_src_mmd.contiguous().view(-1, x_src_mmd.shape[-1])
            x_tar_mmd_flat = x_tar_mmd.contiguous().view(-1, x_tar_mmd.shape[-1])

            loss1 = mmd_loss(x_src01, x_tar1, sigma)
            loss2 = mmd_loss(x_src_mmd_flat, x_tar_mmd_flat, sigma)
            loss = loss2 + loss1

        x_src_out = torch.sigmoid(self.fc2(x_src1))
        x_tar_out = torch.sigmoid(self.fc2(x_tar01))

        return x_src_out, x_tar_out, loss



input_size = 127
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

optimizer = optim.Adam(model.parameters(), lr=0.001)

criterion = nn.L1Loss()
#criterion = nn.MSELoss()

sigma = 0.3
lamba=0.3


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
plt.plot(x_tar_out, '#EE2928', label='cnn+lstm')
plt.plot(x_tar_o_label, '#A55BA4', label='target')
plt.plot(x_src_o_label, '#6DBD44', label='source')
plt.plot(xgboost, 'b',  label='xgboost')
plt.plot(lstm1, 'k',  label='lstm')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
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

