import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import pandas as pd

def create_dataset(dataset, look_back):
    '''
    Processing the data
    '''
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]

        dataX.append(a)
        dataY.append(dataset[i + look_back, :])
    TrainX = np.array(dataX)
    Train_Y = np.array(dataY)

    return TrainX, Train_Y

def NormalizeMult(data):
    # normalize used for denormalization
    data = np.array(data)
    normalize = np.arange(2 * data.shape[1], dtype='float64')

    normalize = normalize.reshape(data.shape[1], 2)
    print(normalize.shape)
    for i in range(0, data.shape[1]):
        # Column i
        list = data[:, i]
        listlow, listhigh = np.percentile(list, [0, 100])
        # print(i)
        normalize[i, 0] = listlow
        normalize[i, 1] = listhigh
        delta = listhigh - listlow
        if delta != 0:
            # Row j
            for j in range(0, data.shape[0]):
                data[j, i] = (data[j, i] - listlow) / delta
    return data, normalize

def load_data(battery):
    mat = loadmat('D:/PyCharm/code/py_project/1DCNN-LSTM/' + battery + '.mat')
    counter = 0
    dataset = []
    capacity_data = []

    for i in range(len(mat[battery][0, 0]['cycle'][0])):
        row = mat[battery][0, 0]['cycle'][0, i]
        if row['type'][0] == 'discharge':
            ambient_temperature = row['ambient_temperature'][0][0]

            data = row['data']
            capacity = data[0][0]['Capacity'][0][0]

            for j in range(len(data[0][0]['Voltage_measured'][0])):
                voltage_measured = data[0][0]['Voltage_measured'][0][j]
                current_measured = data[0][0]['Current_measured'][0][j]
                temperature_measured = data[0][0]['Temperature_measured'][0][j]
                current_load = data[0][0]['Current_load'][0][j]
                voltage_load = data[0][0]['Voltage_load'][0][j]
                Time = data[0][0]['Time'][0][j]
                dataset.append([counter + 1, ambient_temperature, capacity,
                                voltage_measured, current_measured,
                                temperature_measured, current_load,
                                voltage_load, Time])

            capacity_data.append([counter + 1, ambient_temperature, capacity])
            counter = counter + 1

    # 创建数据框
    dataset_df = pd.DataFrame(data=dataset,
                              columns=['cycle', 'ambient_temperature',
                                       'capacity', 'voltage_measured',
                                       'current_measured', 'temperature_measured',
                                       'current_load', 'voltage_load', 'Time'])

    capacity_data_df = pd.DataFrame(data=capacity_data,
                                    columns=['cycle', 'ambient_temperature',
                                             'capacity'])
    grouped_data = dataset_df.groupby(['cycle'])
    average_data = grouped_data[['voltage_measured', 'capacity', 'current_measured', 'temperature_measured',
                                 'current_load', 'voltage_load', 'Time']].mean().reset_index()

    # 随机保留一行并删除其余重复行
    # dataset_df = dataset_df.sample(frac=1)  # Shuffle the rows
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'])
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    # dataset_df = dataset_df.drop_duplicates(subset=['cycle', 'capacity'], keep='first')
    return [dataset_df, capacity_data_df]
from sklearn.preprocessing import MinMaxScaler
def normalize_min_max(array):
    scaler = MinMaxScaler()
    normalized_array = scaler.fit_transform(array.reshape(-1, 1))
    return normalized_array.flatten()
B0005, cap5 = load_data('B0005')
B0006, cap6 = load_data('B0006')
B0007, cap7 = load_data('B0007')
B0018, cap18 = load_data('B0018')
selected_columns = [0, 2, 3, 5,8]


cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]
cvt18 = B0018.iloc[:, selected_columns]

cap_series5=cvt5.groupby('cycle')['capacity'].max()
soh5=cap_series5/cap_series5.iloc[0]
soh5=soh5

cap_series6=cvt6.groupby('cycle')['capacity'].max()
soh6=cap_series6/cap_series6.iloc[0]
soh6=soh6

cap_series7=cvt7.groupby('cycle')['capacity'].max()
soh7=cap_series7/cap_series7.iloc[0]
soh7=soh7

cap_series18=cvt18.groupby('cycle')['capacity'].max()
soh18=cap_series18/cap_series18.iloc[0]
soh18=soh18

v7= cvt7[(cvt7['voltage_measured'] > 3.6999) & (cvt7['voltage_measured'] <3.9)]
v5= cvt5[(cvt5['voltage_measured'] >  3.6999) & (cvt5['voltage_measured'] <3.9)]
v6= cvt6[(cvt6['voltage_measured'] >  3.6999) & (cvt6['voltage_measured'] <3.9)]
v18= cvt18[(cvt18['voltage_measured'] >  3.6999) & (cvt18['voltage_measured'] <3.9)]

last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]
last_v6 = v6.groupby('cycle').last().reset_index()
last_vt6 = last_v6.iloc[:, 4]
last_v18 = v18.groupby('cycle').last().reset_index()
last_vt18 = last_v18.iloc[:, 4]


dyj7 = last_vt7.values
dyj5 = last_vt5.values
dyj6 = last_vt6.values
dyj18 = last_vt18.values


soh5 =soh5 .values
soh7 = soh7.values
soh6 = soh6.values
soh18 = soh18.values

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error


scaler_x = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

# 训练集拟合并转换
train_x_scaled = scaler_x.fit_transform(soh6.reshape(-1, 1)).flatten()
train_y_scaled = scaler_y.fit_transform(soh6.reshape(-1, 1)).flatten()

# 测试集仅转换 (使用训练集的参数)
test_x_scaled = scaler_x.transform(soh5.reshape(-1, 1)).flatten()
test_y_scaled = scaler_y.transform(soh5.reshape(-1, 1)).flatten()


# ==========================================
# 3. 创建滑动窗口数据集
# ==========================================
def create_dataset(feature, label, seq_len=30):
    X, y = [], []
    for i in range(len(feature) - seq_len):
        X.append(feature[i: i + seq_len])
        y.append(label[i + seq_len])
    return torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1), \
        torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(-1)


SEQ_LEN =3# 窗口长度，可调
X_train, y_train = create_dataset(train_x_scaled, train_y_scaled, SEQ_LEN)
X_test, y_test = create_dataset(test_x_scaled, test_y_scaled, SEQ_LEN)


# ==========================================
# 4. 定义 LSTM 模型
# ==========================================
class BatteryLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=3):
        super(BatteryLSTM, self).__init__()

        # 1. 局部特征提取 (TCN思想)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # 2. 时序建模
        self.lstm = nn.LSTM(16, hidden_size, num_layers, batch_first=True, dropout=0.3)

        # 3. 自适应融合输出
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LayerNorm(64),  # 相比BN，LN在序列任务中更稳
            nn.LeakyReLU(0.1),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, 1) -> 转置为 (batch, 1, seq_len) 给Conv1d
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)  # 转回来

        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ==========================================
# 5. 训练配置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = BatteryLSTM().to(device)

import torch.nn.functional as F
def criterion(pred, target, lambda1=0.4, lambda2=0.1):

    mse_loss = F.mse_loss(pred, target)

    if pred.size(0) < 3:
        return mse_loss

    d1_pred = pred[1:] - pred[:-1]
    d1_true = target[1:] - target[:-1]

    loss_d1 = F.l1_loss(d1_pred, d1_true)

    d2_pred = d1_pred[1:] - d1_pred[:-1]
    d2_true = d1_true[1:] - d1_true[:-1]

    loss_d2 = F.l1_loss(d2_pred, d2_true)

    return mse_loss + lambda1 * loss_d1 + lambda2 * loss_d2
# criterion = nn.MSELoss()

# criterion = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=8,
    min_lr=1e-4
)
# ==========================================
# 6. 训练循环
# ==========================================
EPOCHS = 300
model.train()
for epoch in range(EPOCHS):

    inputs, targets = X_train.to(device), y_train.to(device)

    outputs = model(inputs)
    loss = criterion(outputs, targets)

    # ===== 1. 反向传播 =====
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # ===== 2. 学习率调度（放这里）=====
    scheduler.step(loss)

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{EPOCHS}], Loss: {loss.item():.6f}')

# ==========================================
# 7. 测试与指标评估
# ==========================================
model.eval()
with torch.no_grad():
    test_inputs = X_test.to(device)
    # 模型预测 (归一化空间)
    y_pred_scaled = model(test_inputs).cpu().numpy()

    # 逆归一化还原回真实的 SOH 数值
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_test.numpy())

# 计算评价指标
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"\n--- 评价指标 (Battery #7) ---")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# ==========================================
# 8. 可视化
# ==========================================
plt.figure(figsize=(10, 6))
plt.plot(y_true, label='Actual SOH (Battery 7)', color='black', linewidth=1.5)
plt.plot(y_pred, label='LSTM Predicted SOH', color='red', linestyle='--')
plt.xlabel('Cycle')
plt.ylabel('SOH')
plt.title('SOH Prediction Result (Standard LSTM Baseline)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 压平为1D ndarray
y_pred = y_pred.flatten()
y_true = y_true.flatten()

# 009
# 保存
np.savetxt("D:/desktop/double prediction model/对比实验/NASA/pre54.csv", y_pred, delimiter=",")
np.savetxt("D:/desktop/double prediction model/对比实验/NASA/soh5.csv", y_true, delimiter=",")