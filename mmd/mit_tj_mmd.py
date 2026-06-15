import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz
import statsmodels.api as sm
import tensorflow as tf
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import dgl
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt
import dgl.nn as dglnn
import dgl.function as fn
from sklearn.preprocessing import MinMaxScaler
import dgl
import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
plt.rc('font', family='Times New Roman')

df34 = pd.read_csv('D:/desktop/result/source/ch34.csv')
df5 = pd.read_csv('D:/desktop/result/source/ch5.csv')

df34 = df34[(df34['Cycle_Index'] != 0) & (df34['Cycle_Index'] != 825)& (df34['Cycle_Index'] != 296)]
df5 = df5[(df5['Cycle_Index'] != 0) & (df5['Cycle_Index'] != 786)]



result34 = df34.groupby('Cycle_Index').last().reset_index()
result5 = df5.groupby('Cycle_Index').last().reset_index()

capacity5 = result5.iloc[:, 9]
first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)


capacity34 = result34.iloc[:, 9]
first_element34 = capacity34.iloc[0]
soh34 = (capacity34 / first_element34)


'''
plt.plot(capacity5, label='ch34', color='g')
plt.plot(capacity34, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()

plt.plot(soh5, label='ch34', color='g')
plt.plot(soh34, label='ch4', color='r')
plt.ylabel('time', fontsize = 13)
plt.xlabel('cycle', fontsize = 13)
plt.legend(loc='upper right')
plt.show()
'''
# 等压降时间
discharge5 = df5[(df5['Discharge_Capacity'] >= 0.0001)]

discharge34 = df34[(df34['Discharge_Capacity'] >= 0.0001)]

v34 = discharge34[(discharge34['Voltage'] > 2.3999) & (discharge34['Voltage'] < 3.520)]
v5 = discharge5[(discharge5['Voltage'] > 2.3999) & (discharge5['Voltage'] < 3.520)]

first_v5 = v5.groupby('Cycle_Index').first().reset_index()
first_vt5 = first_v5.iloc[:, 2]
first_v34 = v34.groupby('Cycle_Index').first().reset_index()
first_vt34 = first_v34.iloc[:, 2]


last_v5 = v5.groupby('Cycle_Index').last().reset_index()
last_vt5 = last_v5.iloc[:, 2]
last_v34 = v34.groupby('Cycle_Index').last().reset_index()
last_vt34 = last_v34.iloc[:, 2]


dyj34 = last_vt34 - first_vt34
dyj5 = last_vt5 - first_vt5

ldyj5 = sm.nonparametric.lowess(dyj5.values, dyj5.index.values, frac=0.2)
sdyj5= pd.DataFrame(ldyj5, index=dyj5.index, columns=['Index', 'Smoothed'])
dyj5=sdyj5.iloc[:, 1]
ldyj34 = sm.nonparametric.lowess(dyj34.values, dyj34.index.values, frac=0.2)
sdyj34 = pd.DataFrame(ldyj34, index=dyj34.index, columns=['Index', 'Smoothed'])
dyj34=sdyj34.iloc[:, 1]

'''
plt.plot(dyj5, label='ch34', color='g')
plt.plot(dyj34, label='ch28', color='b')
plt.ylabel('time', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.legend(loc='upper right')
plt.show()
'''

##### 导入同济数据

cy15=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#15.csv')
cy16=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#18.csv')
cy18=pd.read_csv('D:/desktop/TJ/Dataset_1_NCA_battery/CY45-05_1-#14.csv')

cy15 = cy15[(cy15['cycle number'] != 220) ]
cy16 = cy16[(cy16['cycle number'] != 202) ]

selected_columns = [2,3,4,5,8]
xj15=cy15.iloc[:, selected_columns]
xj16=cy16.iloc[:, selected_columns]
xj18=cy18.iloc[:, selected_columns]

result15 = xj15.groupby('cycle number').last().reset_index()
capacity15 = result15.iloc[:, 3]
first_element15 = capacity15.iloc[0]
soh15 = (capacity15 / first_element15)

result16 = xj16.groupby('cycle number').last().reset_index()
capacity16 = result16.iloc[:, 3]
first_element16 = capacity16.iloc[0]
soh16 = (capacity16 / first_element16)

result18 = xj18.groupby('cycle number').last().reset_index()
capacity18 = result18.iloc[:, 3]
first_element18 = capacity18.iloc[0]
soh18 = (capacity18 / first_element18)

selected_columns1 = [0,2,4,8]
tj15=cy15.iloc[:, selected_columns1]
tj16=cy16.iloc[:, selected_columns1]
tj18=cy18.iloc[:, selected_columns1]

v15 = tj15[(tj15['Ecell/V'] > 3.3999) & (tj15['Ecell/V'] < 3.720)& (tj15['Q discharge/mA.h'] < 10)]
v16 = tj16[(tj16['Ecell/V'] > 3.3999) & (tj16['Ecell/V'] < 3.720)& (tj16['Q discharge/mA.h'] < 10)]
v18 = tj18[(tj18['Ecell/V'] > 3.3999) & (tj18['Ecell/V'] < 3.720)& (tj18['Q discharge/mA.h'] < 10)]

fv15 = v15.groupby('cycle number').first().reset_index()
fvt15 = fv15.iloc[:, 1]
fv16 = v16.groupby('cycle number').first().reset_index()
fvt16 = fv16.iloc[:, 1]
fv18= v18.groupby('cycle number').first().reset_index()
fvt18 = fv18.iloc[:, 1]



last_v15 = v15.groupby('cycle number').last().reset_index()
last_vt15 = last_v15.iloc[:, 1]
last_v16 = v16.groupby('cycle number').last().reset_index()
last_vt16 = last_v16.iloc[:, 1]
last_v18 = v18.groupby('cycle number').last().reset_index()
last_vt18 = last_v18.iloc[:, 1]

dyj15=last_vt15-fvt15
dyj16=last_vt16-fvt16
dyj18=last_vt18-fvt18

## 处理数据
soh16 = soh16.values
soh34 = soh34.values

soh16=soh16.reshape(-1, 1)
soh34=soh34.reshape(-1, 1)

soh34= torch.FloatTensor(soh34)
soh16= torch.FloatTensor(soh16)

x_src_o_label=soh34
x_tar_o_label=soh16

dyj34=dyj34.values.reshape(-1, 1)
dyj16=dyj16.values.reshape(-1, 1)

mmdsource=dyj34[:300]
mmdtarget=dyj16[:300]


scaler = MinMaxScaler()
dyjsource = scaler.fit_transform(dyj34)
dyjtarget = scaler.fit_transform(dyj16)
mmdsource = scaler.fit_transform(mmdsource)
mmdtarget=scaler.fit_transform(mmdtarget)

dyjsource =np.expand_dims(dyjsource, axis=-1)
dyjtarget= np.expand_dims(dyjtarget, axis=-1)
mmdsource= np.expand_dims(mmdsource, axis=-1)
mmdtarget= np.expand_dims(mmdtarget, axis=-1)

dyjsource= torch.FloatTensor(dyjsource)
dyjtarget= torch.FloatTensor(dyjtarget)
mmdsource= torch.FloatTensor(mmdsource)
mmdtarget=torch.FloatTensor(mmdtarget)


x_src_o=dyjsource
x_tar_o=dyjtarget
x_src_o_mmd=mmdsource
x_tar_o_mmd=mmdtarget



class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMNet, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LeakyReLU(inplace=True)
        )
        self.fc2 = nn.Linear(64, output_size)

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
hidden_size = 128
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

optimizer = optim.Adam(model.parameters(), lr=0.007)

#criterion = nn.L1Loss()
criterion = nn.MSELoss()

sigma = 0.3
lamba=0.5


num_epochs = 300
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