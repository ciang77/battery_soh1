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
mmdlabel15=mmdlabel15.reshape(-1, 1)
mmdlabel16=mmdlabel16.reshape(-1, 1)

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
soh15=torch.FloatTensor(soh15)
soh16=torch.FloatTensor(soh16)

mmdlabel15=np.expand_dims(mmdlabel15, axis=-1)
mmdlabel16=np.expand_dims(mmdlabel16, axis=-1)
mmdlabel15= torch.FloatTensor(mmdlabel15)
mmdlabel16= torch.FloatTensor(mmdlabel16)



# 源域数据和目标域数据
x_src_o=dyj16
x_tar_o=dyj15

# 用于mmd计算的源域数据和目标域数据
x_src_o_mmd=mmd16
x_tar_o_mmd=mmd15

#源域数据和目标域数据的标签
x_src_o_label=mmdlabel16
x_tar_o_label=mmdlabel15


######

import torch
import torch.nn as nn


class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.LeakyReLU(inplace=True)
        )
        self.fc2 = nn.Linear(256, output_size)

    def forward(self, x_src, x_tar, x_src_mmd, x_tar_mmd, x_src_o_label, x_tar_o_label, sigma):
        loss = 0

        # Process x_tar_o_mmd
        _, (h_tar, _) = self.lstm(x_tar_mmd)
        x_tar1 = self.fc1(h_tar[-1])

        # Process x_src_o
        _, (h_src, _) = self.lstm(x_src)
        x_src1 = self.fc1(h_src[-1])

        # Process x_tar_o
        _, (h_tar00, _) = self.lstm(x_tar)
        x_tar01 = self.fc1(h_tar00[-1])

        # Process x_src_o_mmd
        _, (h_src00, _) = self.lstm(x_src_mmd)
        x_src01 = self.fc1(h_src00[-1])

        # Process source mapping
        _, (h_src_label, _) = self.lstm(x_src_o_label)
        x_src_label_c_01 = self.fc1(h_src_label[-1])

        # Process target mapping
        _, (h_tar_label, _) = self.lstm(x_tar_o_label)
        x_tar_label_c_01 = self.fc1(h_tar_label[-1])

        # Calculate MMD loss if training
        if self.training:
            loss1 = mmd_loss(x_src01, x_tar1, sigma)
            loss2 = mmd_loss(x_src_label_c_01, x_tar_label_c_01, sigma)
            loss = loss + loss1 + loss2

        x_src_out = torch.sigmoid(self.fc2(x_src1))
        x_tar_out = torch.sigmoid(self.fc2(x_tar01))

        return x_src_out, x_tar_out, loss

input_size = 1
hidden_size = 256
num_layers = 1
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

optimizer = optim.Adam(model.parameters(), lr=0.005)

#criterion = nn.L1Loss()
criterion = nn.MSELoss()

sigma = 0.2

num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    x_src_out, x_tar_out, loss = model(x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd,x_src_o_label, x_tar_o_label ,sigma)
    # 使用标签计算损失
    label_loss_src = criterion(x_src_out, x_src_o_label)
    total_loss = loss + label_loss_src
    total_loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss.item()}")


# 评估模型
model.eval()
with torch.no_grad():
    x_src_out, x_tar_out, _ = model(x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd,x_src_o_label, x_tar_o_label ,sigma)


plt.figure(figsize=(8, 6))
plt.plot(x_tar_out, '#EE2928', label='pre')
plt.plot(soh15, '#A55BA4', label='target')
plt.plot(soh16, 'b', label='source')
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


mse = F.mse_loss(x_tar_out, soh15)
rmse = torch.sqrt(mse)
rmse_value = rmse.item()
print('Test RMSE: %.3f' % rmse_value)

mae = F.l1_loss(x_tar_out,soh15)
mae_value = mae.item()
print('Test MAE: %.3f' % mae_value)


