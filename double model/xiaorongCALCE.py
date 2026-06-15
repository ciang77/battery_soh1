import pandas as pd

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
soh35 = (target_labels1 / first_element1).values

target_labels2 = df2.iloc[:, 2]
first_element2 = target_labels2.iloc[0]
soh36 = (target_labels2 / first_element2).values

target_labels3 = df3.iloc[:, 2]
first_element3 = target_labels3.iloc[0]
soh37 = (target_labels3 / first_element3).values

target_labels4 = df4.iloc[:, 2]
first_element4 = target_labels4.iloc[0]
soh38 = (target_labels4 / first_element4).values


import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error


scaler_x = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

# 训练集拟合并转换
train_x_scaled = scaler_x.fit_transform(soh38.reshape(-1, 1)).flatten()
train_y_scaled = scaler_y.fit_transform(soh38.reshape(-1, 1)).flatten()

# 测试集仅转换 (使用训练集的参数)
test_x_scaled = scaler_x.transform(soh35.reshape(-1, 1)).flatten()
test_y_scaled = scaler_y.transform(soh35.reshape(-1, 1)).flatten()


# ==========================================
# 3. 创建滑动窗口数据集
# ==========================================
def create_dataset(feature, label, seq_len=3):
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
    def __init__(self, input_size=1, hidden_size=32, num_layers=2):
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
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)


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
EPOCHS = 150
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

# 保存
np.savetxt("D:/desktop/double prediction model/消融实验/CALCE/proposed.csv", y_pred, delimiter=",")
np.savetxt("D:/desktop/double prediction model/消融实验/CALCE/True.csv", y_true, delimiter=",")

# MMD 0,031
# wo Piecewise Ridge 0.021