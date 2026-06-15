import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
config = {
    "font.family":'Times New Roman',  # 设置字体类型
    "font.size": 20,
#     "mathtext.fontset":'stix',
}
rcParams.update(config)
# Generate labels
def generate_labels1(sequence_length):
    turn = 1654
    labels = np.zeros((sequence_length, 1), dtype=np.float32)
    labels[:turn] = 1.0
    slope = -1.0 / (sequence_length - turn)
    for i in range(turn, sequence_length):
        labels[i] = 1.0 + slope * (i - turn)
    return labels

labels = generate_labels1(2803)
print("labels",labels.shape)

# plt.plot(labels)
# plt.xlabel('Time')
# plt.ylabel('Label Value')
# plt.title('Generated Labels')
# plt.show()
# plt.clf()

labels3 =labels
# class LSTMModel(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size):
#         super(LSTMModel, self).__init__()
#         self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
#         self.dropout = nn.Dropout(0.2)
#         self.fc = nn.Linear(hidden_size, output_size)
#
#     def forward(self, x):
#         out, _ = self.lstm1(x)
#         out = self.dropout(out[:, -1, :])
#         out = self.fc(out)
#         return out


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=hidden_size, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out

# Read raw data
######没有TCA的
raw_data = pd.read_csv(r'C:\Users\zycyyds\Desktop\features\1_1.csv', index_col=None)
#######有TCA的

#raw_data = pd.read_csv(r'D:\pythonaddress\test\features1\1_1.csv', index_col=None)
print("raw_data",raw_data.shape)

np_data = np.array(raw_data)
#np_data = np_data[-875:]
np_data = np.c_[labels, np_data]

# print("np_data",np_data.shape)

# Scale data
# scaler_1 = MinMaxScaler(feature_range=(0, 1))
# np_data = scaler_1.fit_transform(np_data)

train_data = np_data[-2603:]
test_data = np_data[-430:]

train_data_tensor = torch.Tensor(train_data)
test_data_tensor = torch.Tensor(test_data)

# Function to create input-output pairs
def create_xy(dataset, n_past):
    data_x = []
    data_y = []
    for i in range(n_past, len(dataset)):
        data_x.append(dataset[i - n_past:i, 1:])  # Exclude the label column from input
        data_y.append(dataset[i, 0])  # The label is at the first column
    return torch.Tensor(data_x), torch.Tensor(data_y)

# Create input-output pairs for training and testing
train_x, train_y = create_xy(train_data, 5)
test_x, test_y = create_xy(test_data, 5)

# Define the LSTM model using PyTorch


# Instantiate the model
input_size = 10  # Assuming 10 features in the input data
hidden_size = 64
output_size = 1
model = LSTMModel(input_size, hidden_size, output_size)



# Convert PyTorch tensors to DataLoader
train_dataset = TensorDataset(train_x, train_y)
train_loader = DataLoader(train_dataset, batch_size=20, shuffle=True)
###########################################没有正则化的##################
# Loss function and optimizer
# criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters())
#
# # Training the model
# epochs = 50
# for epoch in range(epochs):
#     total_loss = 0.0
#     for inputs, labels in train_loader:
#         optimizer.zero_grad()
#         outputs = model(inputs)
#         loss = criterion(outputs.squeeze(), labels)
#         loss.backward()
#         optimizer.step()
#
#         total_loss += loss.item()
#
#     # 计算平均损失
#     average_loss = total_loss / len(train_loader)
#
#     # 每10轮输出一次损失
#     if epoch % 10 == 0:
#         print(f'Epoch [{epoch + 1}/{epochs}], Loss: {average_loss:.4f}')

# ########################################有正则化的
# # 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)  # 设置 weight_decay 参数

epochs = 60
# 训练过程
for epoch in range(epochs):
    total_loss = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs.squeeze(), labels)

        # 添加 L2 正则化项
        l2_regularization = 0.0
        for param in model.parameters():
            l2_regularization += torch.norm(param, p=2)  # p=2 表示 L2 范数

        #loss += lambda * l2_regularization  # lambda 是正则化系数，可以调整以控制正则化的强度
        #loss += 0.001 * l2_regularization

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # 计算平均损失
    average_loss = total_loss / len(train_loader)

    # 每10轮输出一次损失
    if epoch % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {average_loss:.4f}')

# Print the model summary
print(model)

# Make predictions on the test set
with torch.no_grad():
    model.eval()
    predictions = model(test_x)

print("predict",predictions.shape)
########################################
target_predictions_np = predictions
target_label1_np = labels3[-425:]
print("target_predictions_np",target_predictions_np.shape)
print("target_label1_np",target_label1_np.shape)
# 计算均方根误差（RMSE）
rmse = np.sqrt(mean_squared_error(target_label1_np, target_predictions_np))

# 计算均方误差（MSE）
mse = mean_squared_error(target_label1_np, target_predictions_np)

# 计算平均绝对误差（MAE）
mae = mean_absolute_error(target_label1_np, target_predictions_np)

# 计算R2分数（决定系数）
r2 = r2_score(target_label1_np, target_predictions_np)

print("RMSE:", rmse)
print("MSE:", mse)
print("MAE:", mae)
print("R2 Score:", r2)
###################################################################

# print(predictions)
# Create a zero array with the same shape as predictions
#predictions = scaler_1.inverse_transform(np.c_[predictions.numpy(), np.zeros_like(predictions.numpy())])[:, 0]

#zero_array = np.zeros_like(predictions.numpy())
#predictions = scaler_1.inverse_transform(np.c_[predictions.numpy(), zero_array])[:, 0]
# Inverse transform the scaled predictions and original values
#predictions = scaler_1.inverse_transform(np.c_[predictions.numpy(), np.zeros_like(predictions.numpy())])[:, 0]
# predictions = scaler_1.inverse_transform(np.c_[predictions.numpy(), np.zeros_like(predictions.numpy())])[:, 0]
#
#originals = scaler_1.inverse_transform(np.c_[test_y.numpy(), np.zeros_like(test_y.numpy())])[:, 0]

# Print the predictions and original values
# print("Predictions: ", predictions)
# print("Originals: ", originals)

# Read target data

# target_data = pd.read_csv(r'C:\Users\zycyyds\Desktop\features\3_3.csv', index_col=None)
target_data = pd.read_csv(r'C:\Users\zycyyds\Desktop\features\3_3.csv', index_col=None)
print("target_data",target_data.shape)

target_data = np.array(target_data)

#target_data = target_data[-128:]


# def generate_labels2(sequence_length):
#     labels = np.zeros((sequence_length, 1), dtype=np.float32)
#     labels[:1627] = 821
#     slope = -821.0 / (sequence_length - 1627)
#     for i in range(1627, sequence_length):
#         labels[i] = 821 + slope * (i - 1627)
#     return labels
def generate_labels2(sequence_length):
    turn = 322
    labels = np.zeros((sequence_length, 1), dtype=np.float32)
    labels[:turn] = 1.0
    slope = -1.0 / (sequence_length - turn)
    for i in range(turn, sequence_length):
        labels[i] = 1.0 + slope * (i - turn)
    return labels

all_test = 434
target_label = generate_labels2(all_test)
plt.plot(target_label)
plt.xlabel('Time')
plt.ylabel('Label Value')
plt.title('Generated Labels')
#plt.show()
plt.clf()
print("target_label",target_label.shape)
target_label1 = target_label[-(all_test-30):]

# print("Length of target_label:", target_label.shape)
# print("First few elements of target_label:", target_label)

# for i in range(0, 128):
#     target_label.append(128 - i)
target_data = np.c_[target_label, target_data]
# print("target_data",target_data.shape)
scaler_2 = MinMaxScaler(feature_range=(0, 1))
target_data = scaler_2.fit_transform(target_data)

# print("Scaled target_data shape:", target_data.shape)
# print("First few rows of scaled target_data:", target_data[:5])

target_train = target_data[-200:]
print("target_train",target_train.shape)
#target_train = target_data[:300] #+ target_data[-300:]

target_test = target_data[-all_test:]

# Convert target data to PyTorch tensors
target_train_tensor = torch.Tensor(target_train)
target_test_tensor = torch.Tensor(target_test)

# Create input-output pairs for target training and testing
target_train_x, target_train_y = create_xy(target_train, 30)
target_test_x, target_test_y = create_xy(target_test, 30)

# print("Length of target_train_x:", len(target_train_x))
# print("Length of target_train_y:", len(target_train_y))

# Fine-tune the model on target data
target_optimizer = optim.Adam(model.parameters())  # Use a new optimizer
target_criterion = nn.MSELoss()

# Convert PyTorch tensors to DataLoader for target training
target_train_dataset = TensorDataset(target_train_x, target_train_y)
target_train_loader = DataLoader(target_train_dataset, batch_size=20, shuffle=True)


target_optimizer1 = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # 设置 weight_decay 参数
epochs = 30
# 训练过程
for epoch in range(epochs):
    total_loss1 = 0.0
    for inputs, labels in target_train_loader:
        target_optimizer1.zero_grad()
        outputs = model(inputs)
        loss = target_criterion(outputs.squeeze(), labels)

        # 添加 L2 正则化项
        l2_regularization = 0.0
        for param in model.parameters():
            l2_regularization += torch.norm(param, p=2)  # p=2 表示 L2 范数

        #loss += lambda * l2_regularization  # lambda 是正则化系数，可以调整以控制正则化的强度
        #loss += 0.001 * l2_regularization

        loss.backward()
        target_optimizer1.step()

        total_loss1 += loss.item()

    # 计算平均损失
    average_loss = total_loss1 / len(train_loader)

    # 每10轮输出一次损失
    if epoch % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {average_loss:.4f}')



# Make predictions on the target test set

with torch.no_grad():
    model.eval()
    target_predictions = model(target_test_x)

print("target_predictions",target_predictions.shape)

# 将 PyTorch 张量转换为 NumPy 数组
target_predictions_np = target_predictions.numpy()

# 创建 DataFrame
df = pd.DataFrame(target_predictions_np, columns=["Prediction"])

# 保存 DataFrame 到 CSV 文件
df.to_csv("target_prediction_weizhi.csv", index=False)



# Inverse transform the scaled predictions and original values for the target test set
#target_predictions = scaler_2.inverse_transform(np.c_[target_predictions.numpy(), np.zeros_like(target_predictions.numpy())])[:, 0]
#target_originals = scaler_2.inverse_transform(np.c_[target_test_y.numpy(), np.zeros_like(target_test_y.numpy())])[:, 0]
# target_predictions = scaler_2.inverse_transform(target_predictions)
# Print the target predictions and original values
# print("Target Predictions: ", target_predictions)
# print("Target Originals: ", target_originals)

# 将 target_predictions 乘以 127 并加上 1
scaled_predictions1 = target_predictions * 127 + 1


# Plot the results for the target data
target_X = np.arange(30, all_test)
plt.plot(target_X, target_label1, color='red', label='Real')
plt.plot(target_X, target_predictions, color='blue', label='Predicted')
plt.title('RUL Prediction')
plt.xlabel('Time/10s')
plt.ylabel('Remaining life')
plt.legend()
plt.show()
target_predictions_np = target_predictions#.numpy()
target_label1_np = target_label1#.numpy()

# 计算均方根误差（RMSE）
rmse = np.sqrt(mean_squared_error(target_label1_np, target_predictions_np))

# 计算均方误差（MSE）
mse = mean_squared_error(target_label1_np, target_predictions_np)

# 计算平均绝对误差（MAE）
mae = mean_absolute_error(target_label1_np, target_predictions_np)

# 计算R2分数（决定系数）
r2 = r2_score(target_label1_np, target_predictions_np)

print("RMSE:", rmse)
print("MSE:", mse)
print("MAE:", mae)
print("R2 Score:", r2)