import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat

from scipy.interpolate import CubicSpline

plt.rcParams['font.family'] = 'Times New Roman'
SINGLE_ATTENTION_VECTOR = False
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
selected_columns = [0, 2, 3, 5,8]
cvt7 = B0007.iloc[:, selected_columns]
cvt5 = B0005.iloc[:, selected_columns]
cvt6 = B0006.iloc[:, selected_columns]

selected_columns1 = [0, 3, 4,8]

v7= cvt7[(cvt7['voltage_measured'] > 3.8) & (cvt7['voltage_measured'] <4.05)]
v5= cvt5[(cvt5['voltage_measured'] > 3.6999)  & (cvt5['voltage_measured'] < 4.0)]
v6= cvt6[(cvt6['voltage_measured'] > 3.6999)  & (cvt6['voltage_measured'] < 4.0)]


last_v7 = v7.groupby('cycle').last().reset_index()
last_vt7 = last_v7.iloc[:, 4]
last_v5 = v5.groupby('cycle').last().reset_index()
last_vt5 = last_v5.iloc[:, 4]
last_v6 = v6.groupby('cycle').last().reset_index()
last_vt6 = last_v6.iloc[:, 4]

dyj7 = last_vt7
dyj5 = last_vt5
dyj6 = last_vt6

capacity7=last_v7.iloc[:, 1]
capacity5=last_v5.iloc[:, 1]
capacity6=last_v6.iloc[:, 1]

first_element7 = capacity7.iloc[0]
soh7 = (capacity7 / first_element7)

first_element5 = capacity5.iloc[0]
soh5 = (capacity5 / first_element5)

first_element6 = capacity6.iloc[0]
soh6 = (capacity6 / first_element6)

max_temp_idx7 = cvt7.groupby('cycle')['temperature_measured'].idxmax()
f7=cvt7.loc[max_temp_idx7].reset_index(drop=True)
max_Temperature7=f7.iloc[:, 3]
maxt7=f7.iloc[:, 4]

max_temp_idx5 = cvt5.groupby('cycle')['temperature_measured'].idxmax()
f5=cvt5.loc[max_temp_idx5].reset_index(drop=True)
max_Temperature5=f5.iloc[:, 3]
maxt5=f5.iloc[:, 4]

max_temp_idx6 = cvt6.groupby('cycle')['temperature_measured'].idxmax()
f6=cvt6.loc[max_temp_idx6].reset_index(drop=True)
max_Temperature6=f6.iloc[:, 3]
maxt6=f6.iloc[:, 4]

def min_max_normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr

maxt5 = min_max_normalize(maxt5)
maxt6 = min_max_normalize(maxt6)
maxt7 = min_max_normalize(maxt7)


data_array7 = soh7.values
data_array5 = soh5.values

train_y = data_array7.reshape(-1, 1)
test_y = data_array5.reshape(-1, 1)



import xgboost as xgb

import matplotlib.pyplot as plt

import pandas as pd

import numpy as np

plt.rc('font', family='Times New Roman')


import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# =============================
# Step 1: 构造 DMatrix
# =============================
data_train = xgb.DMatrix(dyj7, label=train_y)
data_test = xgb.DMatrix(dyj5, label=test_y)

watch_list = [(data_train, 'train'), (data_test, 'eval')]

# =============================
# Step 2: 参数设置（优化版）
# =============================
param = {
    'eta': 0.01,                      # 学习率，小学习率更稳健
    'max_depth': 6,                   # 树深度
    'min_child_weight': 1,            # 叶子节点最小权重和
    'subsample': 0.8,                 # 行采样比例
    'colsample_bytree': 0.8,          # 列采样比例
    'gamma': 0.1,                     # 剪枝参数
    'objective': 'reg:squarederror',  # 回归任务
    'lambda': 1,                      # L2 正则化
    'alpha': 0,                       # L1 正则化
    'eval_metric': 'mae'              # 主要评价指标
}

# =============================
# Step 3: 交叉验证，确定最佳迭代次数
# =============================
cv_results = xgb.cv(
    params=param,
    dtrain=data_train,
    num_boost_round=2000,
    nfold=5,
    metrics={'mae'},
    early_stopping_rounds=50,
    seed=42,
    verbose_eval=False
)

best_num_boost_round = len(cv_results)  # 取到早停后最佳迭代次数
print("Best num_boost_round:", best_num_boost_round)

# =============================
# Step 4: 训练模型（早停）
# =============================
bst = xgb.train(
    params=param,
    dtrain=data_train,
    num_boost_round=best_num_boost_round,
    evals=watch_list,
    early_stopping_rounds=50,
    verbose_eval=50
)

# =============================
# Step 5: 预测
# =============================
y_pred = bst.predict(data_test)
print("len(test_y):", len(test_y))
print("len(y_pred):", len(y_pred))

# =============================
# Step 6: 可视化
# =============================
plt.figure(figsize=(8, 6))
plt.plot(y_pred, '#EE2928', label='Prediction')
plt.plot(test_y, '#A55BA4', label='Actual')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(loc='lower left', fontsize=15, framealpha=0)
plt.tight_layout()
plt.show()

# =============================
# Step 6: 残差可视化（修复版本）
# =============================
residuals = np.array(test_y) - np.array(y_pred)

plt.figure(figsize=(8, 6))
plt.scatter(np.arange(len(residuals)), residuals, c='blue', alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Cycle Num', fontsize=15)
plt.ylabel('Residual (Actual - Pred)', fontsize=15)
plt.title('Residual Distribution', fontsize=18)
plt.show()


# =============================
# Step 7: 评价指标
# =============================
rmse = np.sqrt(mean_squared_error(test_y, y_pred))
mae = mean_absolute_error(test_y, y_pred)
r2 = r2_score(test_y, y_pred)

# 避免 test_y 里有 0 导致 MAPE 崩溃
mape = np.mean(np.abs((test_y - y_pred) / (test_y + 1e-8))) * 100

print(f'Test RMSE: {rmse:.6f}')
print(f'Test MAE:  {mae:.6f}')
print(f'Test R²:   {r2:.6f}')
print(f'Test MAPE: {mape:.2f}%')




