import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family'] = 'Times New Roman'
dir_path1 = r'D:/PyCharm/code/py_project/CALCE/CS2_35.csv'  # CSV 文件路径
dir_path2 = r'D:/PyCharm/code/py_project/CALCE/CS2_36.csv'
dir_path3 = r'D:/PyCharm/code/py_project/CALCE/CS2_37.csv'
dir_path4 = r'D:/PyCharm/code/py_project/CALCE/CS2_38.csv'

df1 = pd.read_csv(dir_path1)
df2 = pd.read_csv(dir_path2)
df3 = pd.read_csv(dir_path3)
df4 = pd.read_csv(dir_path4)

soh1=df1["SoH"]
soh2=df2["SoH"]
soh3=df3["SoH"]
soh4=df4["SoH"]


target_labels1 = df1.iloc[:, 2]
first_element1 = target_labels1.iloc[0]
pre_soh1 = (target_labels1 / first_element1)

target_labels2 = df2.iloc[:, 2]
first_element2 = target_labels2.iloc[0]
pre_soh2 = (target_labels2 / first_element2)

target_labels3 = df3.iloc[:, 2]
first_element3 = target_labels3.iloc[0]
pre_soh3 = (target_labels3 / first_element3)

target_labels4 = df4.iloc[:, 2]
first_element4 = target_labels4.iloc[0]
pre_soh4 = (target_labels4 / first_element4)





ccct1=df1["CCCT"]
ccct2=df2["CCCT"]
ccct3=df3["CCCT"]
ccct4=df4["CCCT"]



from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# 假设 ccct1 是一个 Series
scaler.fit(ccct1.values.reshape(-1, 1))   # 变成二维
ccct1 = scaler.transform(ccct1.values.reshape(-1, 1))

scaler.fit(ccct2.values.reshape(-1, 1))   # 变成二维
ccct2 = scaler.transform(ccct2.values.reshape(-1, 1))

scaler.fit(ccct3.values.reshape(-1, 1))   # 变成二维
ccct3 = scaler.transform(ccct3.values.reshape(-1, 1))

scaler.fit(ccct4.values.reshape(-1, 1))   # 变成二维
ccct4 = scaler.transform(ccct4.values.reshape(-1, 1))

# >=是前百分之多少，<=是后百分之多少
# 0.3是百分之七十，依次类推
# 训练37
X2 =ccct3
Y2=pre_soh3
# Y2.to_csv('D:/desktop/cs37.csv', index=False)

# 测试集
X1 = ccct2[:468]
X11 = ccct2[468:]

Y1 =pre_soh2[:468]
Y11 =pre_soh2[468:]

# Y1.to_csv('D:/desktop/cs36-0.5.csv', index=False)
# Y11.to_csv('D:/desktop/cs36-0.50.csv', index=False)
#


import numpy as np

def create_dataset(series, timesteps=10):
    X, y = [], []
    for i in range(len(series) - timesteps):
        X.append(series[i:i+timesteps])
        y.append(series[i+timesteps])
    return np.array(X), np.array(y)

# ========== 训练集 ==========
timesteps = 10
train_data = X2.flatten()   # (N,)
train_Y = pre_soh3.to_numpy().flatten()

train_X, train_Y_array = create_dataset(train_data, timesteps)
train_Y_array = train_Y[timesteps:]  # 对齐 Y
train_X = train_X.reshape(train_X.shape[0], timesteps, 1)  # (样本数, 10, 1)
train_Y_array = train_Y_array.reshape(-1, 1)

# ========== 测试集 ==========
test_data = X11.flatten()
test_Y = Y11.to_numpy().flatten()

test_X, test_Y_array = create_dataset(test_data, timesteps)
test_Y_array = test_Y[timesteps:]
test_X = test_X.reshape(test_X.shape[0], timesteps, 1)
test_Y_array = test_Y_array.reshape(-1, 1)

import torch
import torch.nn as nn

class BatteryRNN(nn.Module):
    def __init__(self, input_size=1, hidden_dim=64, num_layers=1, mode='LSTM', dropout=0.2):
        super(BatteryRNN, self).__init__()
        self.hidden_dim = hidden_dim

        if mode == 'LSTM':
            self.cell = nn.LSTM(input_size=input_size, hidden_size=hidden_dim,
                                num_layers=num_layers, batch_first=True, dropout=dropout)
        elif mode == 'GRU':
            self.cell = nn.GRU(input_size=input_size, hidden_size=hidden_dim,
                               num_layers=num_layers, batch_first=True, dropout=dropout)
        elif mode == 'RNN':
            self.cell = nn.RNN(input_size=input_size, hidden_size=hidden_dim,
                               num_layers=num_layers, batch_first=True, nonlinearity='tanh')
        else:
            raise ValueError("mode should be 'LSTM', 'GRU', or 'RNN'")

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x shape: (batch_size, timesteps, input_size)
        out, _ = self.cell(x)
        out = out[:, -1, :]  # 取最后一个时间步
        out = self.fc(out)
        return out


def train_model(train_X, train_Y, test_X, test_Y,
                hidden_dim=64, num_layers=1, mode='LSTM',
                lr=1e-3, epochs=100, batch_size=32, device='cpu'):
    model = BatteryRNN(hidden_dim=hidden_dim, num_layers=num_layers, mode=mode)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # 转成 torch tensor
    train_X_t = torch.from_numpy(train_X).float().to(device)
    train_Y_t = torch.from_numpy(train_Y).float().to(device)
    test_X_t = torch.from_numpy(test_X).float().to(device)
    test_Y_t = torch.from_numpy(test_Y).float().to(device)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(train_X_t)
        loss = criterion(output, train_Y_t)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(test_X_t)
                val_loss = criterion(val_pred, test_Y_t)
            print(f'Epoch {epoch + 1}/{epochs} - Train Loss: {loss.item():.6f} | Val Loss: {val_loss.item():.6f}')

    return model

def predict(model, X, device='cpu'):
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()
    return y_pred

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = train_model(train_X, train_Y_array, test_X, test_Y_array,
                    hidden_dim=128, num_layers=2, mode='LSTM',
                    lr=1e-3, epochs=200, batch_size=16, device=device)

y_pred = predict(model, test_X, device=device)

plt.plot(test_Y_array, label='Actual SoH', color='r')
plt.plot(y_pred,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()


from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(test_Y_array, y_pred))
print('Test RMSE: %.6f' % rmse)
mae = mean_absolute_error(test_Y_array,y_pred)
print('Test MAE: %.6f' % mae)

# import pandas as pd
#
# # 假设 y_pred 是 (samples, 1) 或 (samples,) 的 numpy 数组
# y_pred = y_pred.reshape(-1)  # 确保是一维
#
# # 转成 DataFrame
# df = pd.DataFrame({'y_pred': y_pred})
#
# # 保存为 CSV
# df.to_csv('yhat_36_1_0.5.csv', index=False)
# print("预测结果已保存为 yhat_36_1_0.5.csv")
