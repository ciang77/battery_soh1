import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rc('font', family='Times New Roman')
######导入数据
soh15 = pd.read_csv('D:/pycharm/mmd/soh15.csv')
soh16 = pd.read_csv('D:/pycharm/mmd/soh16.csv')
soh18 = pd.read_csv('D:/pycharm/mmd/soh18.csv')
soh16_ = pd.read_csv('D:/pycharm/mmd/soh16_.csv')

a5 = np.loadtxt('D:/pycharm/mmd/a5.csv', delimiter=',')
a7 = np.loadtxt('D:/pycharm/mmd/a7.csv', delimiter=',')
a8 = np.loadtxt('D:/pycharm/mmd/a8.csv', delimiter=',')
a7_ = np.loadtxt('D:/pycharm/mmd/a7_.csv', delimiter=',')



soh15=soh15['Q discharge/mA.h']
soh16=soh16['Q discharge/mA.h']
soh18=soh18['Q discharge/mA.h']
label=soh16_['Q discharge/mA.h']

soh6 = soh16.values
soh5 = soh15.values
soh18=soh18.values
label=label.values

soh16=soh6.reshape(-1, 1)
soh15=soh5.reshape(-1, 1)


dyj15=a5.reshape(-1, 1)
dyj16=a7.reshape(-1, 1)
dyj18=a8.reshape(-1, 1)
test=a7_.reshape(-1, 1)

result = np.concatenate((dyj16,test))
result_label=np.concatenate((soh6,label))

from sklearn.preprocessing import MinMaxScaler
import numpy as np

scaler = MinMaxScaler()
dyj16 = scaler.fit_transform(dyj16)
dyj15 = scaler.fit_transform(dyj15)
dyj18 = scaler.fit_transform(dyj18)
test=scaler.fit_transform(test)
result=scaler.fit_transform(result)

dyj15 =np.expand_dims(dyj15, axis=-1)
dyj16= np.expand_dims(dyj16, axis=-1)
dyj18= np.expand_dims(dyj18, axis=-1)
test= np.expand_dims(test, axis=-1)
result= np.expand_dims(result, axis=-1)

dyj15= torch.FloatTensor(dyj15)
dyj16= torch.FloatTensor(dyj16)
dyj18= torch.FloatTensor(dyj18)
test=torch.FloatTensor(test)
result=torch.FloatTensor(result)


soh15= torch.FloatTensor(soh15)
soh16= torch.FloatTensor(soh16)
######

import torch
import torch.nn as nn

class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()
        self.mapping = nn.Linear(1, 1000)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Sequential(nn.Linear(hidden_size, 256), nn.LeakyReLU(inplace=True))
        self.fc2 = nn.Linear(256, output_size)

    def forward(self, x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd, x_src_o_label, x_tar_o_label, x_src_c_mmd,
                x_tar_c_mmd, sigma):

        loss = 0
        # Process x_tar_o_mmd
        x_tar0, _ = self.lstm(x_tar_o_mmd)
        x_tar0 = x_tar0[:, -1, :]
        x_tar1 = self.fc1(x_tar0)

        # Process x_src_o
        x_src0, _ = self.lstm(x_src_o)
        x_src0 = x_src0[:, -1, :]
        x_src1 = self.fc1(x_src0)

        # Process x_tar_o
        x_tar00, _ = self.lstm(x_tar_o)
        x_tar00 = x_tar00[:, -1, :]
        x_tar01 = self.fc1(x_tar00)

        # Process x_src_o_mmd
        x_src00, _ = self.lstm(x_src_o_mmd)
        x_src00 = x_src00[:, -1, :]
        x_src01 = self.fc1(x_src00)

        # Process source mapping
        src_mapping1 = self.mapping(x_src_o_label)
        src_mapping2 = src_mapping1.view(src_mapping1.size(0), 1000, 1).repeat(1, 1, 1)
        src_mapping3 = src_mapping2.repeat(1, 1, 1)

        # Process concatenation of x_src_c_mmd and src_mapping2
        src_cat = torch.cat((x_src_c_mmd, src_mapping2), 2)
        x_src_data_c_01, _ = self.lstm(src_cat)
        x_src_data_c_01 = x_src_data_c_01[:, -1, :]
        x_src_data_c_02 = self.fc1(x_src_data_c_01)

        # Process target mapping
        tar_mapping1 = self.mapping(x_tar_o_label)
        tar_mapping2 = tar_mapping1.view(tar_mapping1.size(0), 1000, 1).repeat(1, 1, 1)
        tar_mapping3 = tar_mapping2.repeat(1, 1, 1)

        # Process concatenation of x_tar_c_mmd and tar_mapping2
        tar_cat = torch.cat((x_tar_c_mmd, tar_mapping2), 2)
        x_tar_data_c_01, _ = self.lstm(tar_cat)
        x_tar_data_c_01 = x_tar_data_c_01[:, -1, :]
        x_tar_data_c_02 = self.fc1(x_tar_data_c_01)

        # Process source labels
        x_src_label_c_01, _ = self.lstm(src_mapping3)
        x_src_label_c_01 = x_src_label_c_01[:, -1, :]
        x_src_label_c_02 = self.fc1(x_src_label_c_01)

        # Process target labels
        x_tar_label_c_01, _ = self.lstm(tar_mapping3)
        x_tar_label_c_01 = x_tar_label_c_01[:, -1, :]
        x_tar_label_c_02 = self.fc1(x_tar_label_c_01)

        # Calculate MMD loss if training
        if self.training:
            loss1 = mmd_loss(x_src01, x_tar1, sigma)
            loss2 = mmd_loss(x_src_data_c_02, x_tar_data_c_02, sigma)
            loss3 = mmd_loss(x_src_label_c_02, x_tar_label_c_02, sigma)
            loss = loss + loss1 + loss2 + loss3

        x_src_out = torch.sigmoid(self.fc2(x_src1))
        x_tar_out = torch.sigmoid(self.fc2(x_tar01))
        return x_src_out, x_tar_out, loss


input_size = 1
hidden_size = 50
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

mmd_loss_fn = mmd_loss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

mse_loss_fn = nn.L1Loss()
#mse_loss_fn = nn.MSELoss()


epochs=300
lambda_mmd = 0.25

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    source_output = model(dyj15)
    target_output = model(dyj16)

    regression_loss = mse_loss_fn(source_output, soh15)  # 示例损失计算

    mmd = mmd_loss_fn(source_output, target_output)  # 示例MMD损失计算
    loss =regression_loss+lambda_mmd * mmd
    loss.backward()
    optimizer.step()
    print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item()}')

model.eval()
with torch.no_grad():
    target_outputs = model(result)

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
plt.plot(result_label, '#EE2928', label='real')
plt.plot(target_outputs, '#A55BA4', label='pre')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(result_label, target_outputs))
print('Test RMSE: %.3f' % rmse)
mae = mean_absolute_error(result_label, target_outputs)
print('Test MAE: %.3f' % mae)


