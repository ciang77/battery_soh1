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
train_x_scaled = scaler_x.fit_transform(soh37.reshape(-1, 1)).flatten()
train_y_scaled = scaler_y.fit_transform(soh37.reshape(-1, 1)).flatten()

# 测试集仅转换 (使用训练集的参数)
test_x_scaled = scaler_x.transform(soh35.reshape(-1, 1)).flatten()
test_y_scaled = scaler_y.transform(soh35.reshape(-1, 1)).flatten()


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


SEQ_LEN =5# 窗口长度，可调
X_train, y_train = create_dataset(train_x_scaled, train_y_scaled, SEQ_LEN)
X_test, y_test = create_dataset(test_x_scaled, test_y_scaled, SEQ_LEN)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# =====================================================
# 0. 设备
# =====================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =====================================================
# 1. Attention模块
# =====================================================
class Attention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.attn = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B, T, H)
        w = torch.softmax(self.attn(x), dim=1)
        return torch.sum(w * x, dim=1)

# =====================================================
# 2. TCN Block（简化版）
# =====================================================
class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.act = nn.ReLU()

    def forward(self, x):
        # x: (B, C, T)
        return self.act(self.conv(x))

# =====================================================
# 3. 论文级 SOH模型
# =====================================================
class SOHNet(nn.Module):
    def __init__(self, input_size=1, hidden=256):
        super().__init__()

        self.tcn = TCNBlock(input_size, 32)

        self.gru = nn.GRU(
            input_size=32,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.attn = Attention(hidden * 2)

        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (B, T, 1)

        x = x.transpose(1, 2)        # (B,1,T)
        x = self.tcn(x)              # (B,32,T)
        x = x.transpose(1, 2)        # (B,T,32)

        out, _ = self.gru(x)         # (B,T,2H)
        out = self.attn(out)         # (B,2H)

        return self.fc(out)

# =====================================================
# 4. Loss函数（趋势约束 + Huber）
# =====================================================
def loss_fn(pred, target):
    huber = F.smooth_l1_loss(pred, target)

    if pred.size(0) > 2:
        d1_pred = pred[1:] - pred[:-1]
        d1_true = target[1:] - target[:-1]
        trend = F.l1_loss(d1_pred, d1_true)
    else:
        trend = 0

    return huber + 0.1 * trend

# =====================================================
# 5. 数据加载（关键）
# =====================================================
train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=32,
    shuffle=False
)

# =====================================================
# 6. 模型 + 优化器
# =====================================================
model = SOHNet().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=4e-4,
    weight_decay=1e-4
)

# =====================================================
# 7. 训练
# =====================================================
EPOCHS = 180

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.6f}")

# =====================================================
# 8. 测试
# =====================================================
model.eval()

y_pred_list = []
y_true_list = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)

        pred = model(x).cpu().numpy()

        y_pred_list.append(pred)
        y_true_list.append(y.numpy())

y_pred = np.vstack(y_pred_list)
y_true = np.vstack(y_true_list)

# =====================================================
# 9. 反归一化（你已有 scaler_y）
# =====================================================
y_pred = scaler_y.inverse_transform(y_pred)
y_true = scaler_y.inverse_transform(y_true)

# =====================================================
# 10. 指标
# =====================================================
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print("\n--- Results ---")
print("MAE :", mae)
print("RMSE:", rmse)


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
np.savetxt("D:/desktop/double prediction model/对比实验/CALCE/pre53.csv", y_pred, delimiter=",")
np.savetxt("D:/desktop/double prediction model/对比实验/CALCE/soh35.csv", y_true, delimiter=",")