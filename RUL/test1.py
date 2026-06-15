import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
channel2=pd.read_csv('D:/desktop/lab_data/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
channel4=pd.read_csv('D:/desktop/lab_data/ch4.csv', encoding='gbk')
# channel5=pd.read_csv('D:/desktop/ch5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab_data/ch6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab_data/ch8.csv', encoding='gbk')

def get_soh(df, max_len=None):
    cap = df[df['电流(A)'] != 0].reset_index(drop=True)
    result = cap.groupby('循环号').last().reset_index()
    capacity = result.iloc[:, 8]
    if max_len:
        capacity = capacity.head(max_len)
    return (capacity / capacity.iloc[0]) * 100

# A 电池（训练）
soh_A = get_soh(channel8, 386).values.astype(np.float32)

# B 电池（测试）
soh_B = get_soh(channel7, 353).values.astype(np.float32)

def build_cycle_hi(length):
    hi = np.arange(length).astype(np.float32)
    hi = (hi - hi.min()) / (hi.max() - hi.min())
    return hi

hi_A = build_cycle_hi(len(soh_A))
hi_B = build_cycle_hi(len(soh_B))

def build_dataset(hi, soh, window):
    X, y = [], []
    for i in range(len(soh) - window):
        seq = np.stack(
            [hi[i:i+window], soh[i:i+window]], axis=1
        )
        X.append(seq)
        y.append(soh[i+window])
    return np.array(X), np.array(y)

WINDOW = 10

X_train, y_train = build_dataset(hi_A, soh_A, WINDOW)
print("训练数据维度:", X_train.shape)  # (N, window, 2)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

model = Sequential([
    LSTM(128, input_shape=(WINDOW, 2)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(
    optimizer=Adam(0.001),
    loss='mse'
)

model.summary()

model.fit(
    X_train,
    y_train,
    epochs=200,
    batch_size=16,
    shuffle=False,
    verbose=1
)

FAILURE_THRESHOLD = 80.0

def recursive_rul_prediction(
    model,
    hi,
    soh,
    start_idx,
    window,
    threshold
):
    # 初始窗口
    curr_hi = hi[start_idx - window:start_idx]
    curr_soh = soh[start_idx - window:start_idx]

    curr_input = np.stack([curr_hi, curr_soh], axis=1)
    curr_input = curr_input.reshape(1, window, 2)

    preds = []
    step_hi = curr_hi[-1]

    for step in range(500):
        pred_soh = model.predict(curr_input, verbose=0)[0, 0]
        preds.append(pred_soh)

        if pred_soh <= threshold:
            break

        # HI 向前推进（关键修正）
        step_hi += 1.0 / len(hi)
        step_hi = min(step_hi, 1.0)

        new_row = np.array([step_hi, pred_soh]).reshape(1, 1, 2)
        curr_input = np.concatenate(
            [curr_input[:, 1:, :], new_row],
            axis=1
        )

    return np.array(preds)

START_POINT = 100

pred_traj = recursive_rul_prediction(
    model,
    hi_B,
    soh_B,
    START_POINT,
    WINDOW,
    FAILURE_THRESHOLD
)

rul_pred = len(pred_traj)

true_fail = np.where(soh_B[START_POINT:] <= FAILURE_THRESHOLD)[0]
rul_true = true_fail[0] if len(true_fail) > 0 else len(soh_B) - START_POINT

print(f"真实 RUL: {rul_true}")
print(f"预测 RUL: {rul_pred}")
print(f"绝对误差: {abs(rul_true - rul_pred)}")

plt.figure(figsize=(10, 6))

plt.plot(soh_B, 'k', label='True SOH')
x_axis = np.arange(START_POINT, START_POINT + len(pred_traj))
plt.plot(x_axis, pred_traj, 'b--', label='LSTM Recursive Prediction')

plt.axhline(FAILURE_THRESHOLD, color='r', linestyle=':')
plt.axvline(START_POINT, color='g', linestyle='-.')

plt.xlabel('Cycle')
plt.ylabel('SOH (%)')
plt.legend()
plt.title('Recursive LSTM-based RUL Prediction')
plt.show()
