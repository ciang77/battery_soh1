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


######

import torch
import torch.nn as nn

class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()
        self.mapping = nn.Linear(1, 256)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Sequential(nn.Linear(hidden_size, 64), nn.LeakyReLU(inplace=True))
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd, x_src_o_label, x_tar_o_label, sigma):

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
        src_mapping2 = src_mapping1.view(src_mapping1.size(0), 256, 1).repeat(1, 1, 1)
        src_mapping3 = src_mapping2.repeat(1, 1, 1)

        # Process target mapping
        tar_mapping1 = self.mapping(x_tar_o_label)
        tar_mapping2 = tar_mapping1.view(tar_mapping1.size(0), 256, 1).repeat(1, 1, 1)
        tar_mapping3 = tar_mapping2.repeat(1, 1, 1)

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
            loss3 = mmd_loss(x_src_label_c_02, x_tar_label_c_02, sigma)
            loss = loss + loss1 + loss3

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

optimizer = optim.Adam(model.parameters(), lr=0.001)

criterion = nn.L1Loss()
#criterion = nn.MSELoss()



sigma = 0.25

num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    x_src_out, x_tar_out, loss = model(x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd, x_src_o_label, x_tar_o_label,  sigma)
    # 使用标签计算损失
    label_loss_src = criterion(x_src_out, x_src_o_label)
    label_loss_tar = criterion(x_tar_out, x_tar_o_label)
    total_loss = loss + label_loss_src + label_loss_tar
    total_loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss.item()}")



# 评估模型
model.eval()
with torch.no_grad():
    x_src_out, x_tar_out, _ = model(x_src_o, x_tar_o, x_src_o_mmd, x_tar_o_mmd, x_src_o_label, x_tar_o_label, sigma)
    print(f"Source Output: {x_src_out}")
    print(f"Target Output: {x_tar_out}")



