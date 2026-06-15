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


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 初始化 LSTM 的隐藏状态和单元状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # LSTM 前向传播
        out, _ = self.lstm(x, (h0, c0))

        # 取 LSTM 最后一个时间步的输出，并传递给全连接层
        out = self.fc(out[:, -1, :])
        return out

# 示例用法
input_size = 1  # 输入特征的维度
hidden_size = 64  # LSTM 隐藏层单元数
num_layers = 2  # LSTM 层数
output_size = 1  # 输出维度，例如回归问题中的预测值维度

# 创建模型实例
model = LSTMModel(input_size, hidden_size, num_layers, output_size)
class MMD_loss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)

        total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
        total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
        L2_distance = ((total0 - total1) ** 2).sum(2)

        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)

        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]

        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.gaussian_kernel(source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num,
                                       fix_sigma=self.fix_sigma)

        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]

        loss = torch.mean(XX + YY - XY - YX)

        return loss

mmd_loss_fn = MMD_loss()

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


