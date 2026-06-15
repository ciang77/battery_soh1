import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')


######导入数据,源域16，目标域15

soh15 = pd.read_csv('D:/desktop/MMD_LSTM/soh15.csv')
soh16 = pd.read_csv('D:/desktop/MMD_LSTM/soh16.csv')
mmdlabel15 = pd.read_csv('D:/desktop/MMD_LSTM/mmdsoh15.csv')
mmdlabel16 = pd.read_csv('D:/desktop/MMD_LSTM/mmdsoh16.csv')

a5 = np.loadtxt('D:/desktop/MMD_LSTM/a5.csv', delimiter=',')
a7 = np.loadtxt('D:/desktop/MMD_LSTM/a7.csv', delimiter=',')
mmd5= np.loadtxt('D:/desktop/MMD_LSTM/mmd5.csv', delimiter=',')
mmd7 = np.loadtxt('D:/desktop/MMD_LSTM/mmd7.csv', delimiter=',')



soh15=soh15['Q discharge/mA.h']
soh16=soh16['Q discharge/mA.h']
mmdlabel15=mmdlabel15['Q discharge/mA.h']
mmdlabel16=mmdlabel16['Q discharge/mA.h']

soh16 = soh16.values
soh15 = soh15.values
mmdlabel15=mmdlabel15.values
mmdlabel16=mmdlabel16.values

soh16=soh16.reshape(-1, 1)
soh15=soh15.reshape(-1, 1)


dyj15=a5.reshape(-1, 1)
dyj16=a7.reshape(-1, 1)
mmd15=mmd5.reshape(-1, 1)
mmd16=mmd7.reshape(-1, 1)



from sklearn.preprocessing import MinMaxScaler
import numpy as np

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



soh15= torch.FloatTensor(soh15)
soh16= torch.FloatTensor(soh16)



# 源域数据和目标域数据
x_src_o=dyj16
x_tar_o=dyj15

# 用于mmd计算的源域数据和目标域数据
x_src_o_mmd=mmd16
x_tar_o_mmd=mmd15

#源域数据和目标域数据的标签
x_src_o_label=soh16
x_tar_o_label=soh15

'''
xgboost=pd.read_csv('D:/desktop/mmd_test/xgboost_pre.csv')
lstm1=pd.read_csv('D:/desktop/mmd_test/lstm_pre1.csv')
cnn_lstm_mmd=pd.read_csv('D:/desktop/mmd_test/cnn_lstm_mmd_3.csv')
cnn_lstm_mmd=cnn_lstm_mmd.iloc[:, 0]

plt.figure(figsize=(8, 6))
plt.plot(cnn_lstm_mmd, '#EE2928', label='cnn+lstm+mmd')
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
'''
######

import torch
import torch.nn as nn


class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()

        # 添加三层的CNN
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # LSTM 层
        self.lstm = nn.LSTM(input_size=128, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)

        # 全连接层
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


        # 处理 x_src_mmd,处理 x_tar_mmd,保留lstm输出计算mmd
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
            loss = loss2+ loss1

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

learning_rate=0.002
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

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

import os
def save_target_outputs_to_csv(x_tar_out,rmse,mae,learning_rate,filename):
    # 创建 DataFrame，将 target_outputs、rmse 和 mae 作为列添加进去
    x_tar_out = x_tar_out.squeeze()
    data_length = len(x_tar_out)

    # 将标量值扩展为与数组长度一致的序列
    rmse = np.full(data_length, rmse)
    mae= np.full(data_length, mae)
    learning_rate = np.full(data_length, learning_rate)

    df = pd.DataFrame({'Prediction': x_tar_out,'RMSE': rmse, 'MAE': mae,'lr1':learning_rate})

    # 检查文件是否存在
    if os.path.exists(filename):
        # 获取文件名和路径的组成部分
        path, ext = os.path.splitext(filename)
        dir_name, file_name = os.path.split(path)

        # 构建新的文件名，添加后缀 '_1' 表示第一次保存的数据，'_2' 表示第二次保存的数据，以此类推
        i = 1
        new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")
        while os.path.exists(new_filename):
            i += 1
            new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")

        # 保存到新的文件中
        df.to_csv(new_filename, index=False)
    else:
        # 如果文件不存在，则创建一个新文件并保存数据
        df.to_csv(filename, index=False)
save_target_outputs_to_csv(x_tar_out.detach().cpu().numpy(),rmse,mae,learning_rate,'D:/desktop/mmd_test/cnn_lstm_mmd.csv')


