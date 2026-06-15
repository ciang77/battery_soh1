import os
from random import seed
from sklearn.metrics import r2_score
import numpy as np

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from tensorflow.keras.layers import Dense, Dropout, Conv1D
from tensorflow.keras.optimizers import Adam

from tensorflow.python.keras import Input
from keras.layers import Dense, Flatten, Conv1D,LeakyReLU,Input
from keras.models import Model
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf

seed_value = 42
tf.random.set_seed(seed_value)

SINGLE_ATTENTION_VECTOR = False

#建立一个CNN模型
def cnn_model(dr1, dense1, look_back):
    inputs = Input(shape=(look_back, INPUT_DIMS)) #输入层
    x = Conv1D(filters=8, kernel_size=1, activation='relu')(inputs)  # , padding = 'same'  #卷积层
    x = Dropout(dr1)(x)         #droupout层
    x = Flatten()(x)                #数据一维化
    output = Dense(dense1)(x)           #输出层
    output = Dense(pre_year, activation='linear')(output)
    model = Model(inputs=[inputs], outputs=output)
    return model

def fit_size(x, y):
    from sklearn import preprocessing
    x_MinMax = preprocessing.MinMaxScaler()
    y_MinMax = preprocessing.MinMaxScaler()
    x = x_MinMax.fit_transform(x)
    y = y_MinMax.fit_transform(y)
    return x, y, y_MinMax

# 定义平铺函数
def flatten(X):
    flattened_X = np.empty((X.shape[0], X.shape[2]))
    for i in range(X.shape[0]):
        flattened_X[i] = X[i, (X.shape[1] - 1), :]
    return (flattened_X)


#数据处理转化成CNN可处理的形式
def create_dataset(dataset, train_y, look_back):  #train_y为标签即循环次数 TrainX训练特征则容量
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back - 1):
        a = dataset[i:(i + look_back), :]
        dataX.append(a)
        y = train_y[(i + look_back):(i + look_back + 1), 0].tolist()
        dataY.append(y)
    TrainX = np.array(dataX)
    Train_Y = pd.DataFrame(dataY).values
    return TrainX, Train_Y

# 数据提取

train_path = 'D:/desktop/B005放电数据集.csv'
train_path_oringe = 'D:/desktop/B0005.csv'
# train_path = 'B0005.csv'
df = pd.read_csv(train_path, encoding='gbk')  # 自动把第一列作为标签列


# 数据切分
train_size = int(df.shape[0] * 0.7)
train = df.iloc[:train_size, :]
test = df.iloc[train_size:, :]
train_y = df.values[:train_size, 0].reshape(-1, 1) # 获取标签数据
test_y = df.values[train_size:, 0].reshape(-1, 1) # 获取标签数据


train_x, train_y, train_y_MinMax = fit_size(train, train_y)
test_x, test_y, test_y_MinMax = fit_size(test, test_y)


INPUT_DIMS = train.shape[1]

pre_year = 1

def objective(trial):
    lr = trial.suggest_uniform('lr', 0.002, 0.1) #学习率
    batch_size = trial.suggest_int('batch_size', 4, 6)#批个数
    dense1 = trial.suggest_int('dense1', 54, 99)
    dr1 = trial.suggest_uniform('dr1', 0.4, 0.6)#随机丢失率
    epochs = trial.suggest_int('epochs', 10, 40)#循环次数
    look_back = trial.suggest_int('look_back', 1, 2)
    train_X, train_Y = create_dataset(train_x, train_y, look_back)  #方法从训练集中生成时间序列数据，train_x是输入特征，train_y是目标值，look_back是时间步。
    train_Y_data = pd.DataFrame(train_Y)  #转化格式
    train_Y_data.dropna(inplace=True)  #删除目标值中的缺失值
    train_X = train_X[:train_Y_data.shape[0]]  #删除多余的特征值
    train_Y = train_Y_data.values #将DataFrame格式的目标值转换为NumPy数组。
    train_X = train_X.astype('float64')
    m = cnn_model(dr1, dense1, look_back)
    optimizer = Adam(lr)            # ADAM优化器
    m.compile(loss='mae', optimizer=optimizer)
    hist = m.fit(train_X, train_Y, epochs=epochs, batch_size=batch_size, verbose=0) #训练模型，使用训练集的数据进行训练，epochs为循环次数，batch_size为批大小，verbose=0表示不输出训练过程中的信息。
    mae = hist.history['loss'][-1] #指定最后一个损失值
    #rmae = mae / np.mean(train_y)
    return mae



parameters =  {'lr': 0.002329824328245974, 'batch_size': 4, 'dense1': 85, 'dr1': 0.5777687768322071, 'epochs': 31, 'look_back': 2}

lr = parameters['lr']
dr1 = parameters['dr1']
look_back = parameters['look_back']
batch_size = parameters['batch_size']
dense1 = parameters['dense1']
epochs = parameters['epochs']

train_X, train_Y = create_dataset(train_x, train_y, look_back)


m = cnn_model(dr1, dense1, look_back)
optimizer = Adam(lr)
m.compile(loss='mae', optimizer=optimizer)
hist = m.fit(train_X, train_Y, epochs=epochs, batch_size=batch_size)

test_X, test_Y = create_dataset(test_x, test_y, look_back)
test_X = test_X.astype('float64')
pred_y = m.predict(test_X)
mae = mean_absolute_error(test_Y, pred_y)
rmse = mean_squared_error(test_Y, pred_y)** 0.5
print("MAE = {} ".format(mae))
print("RMSE = {}".format(rmse))

plt.plot(pred_y, label='Actual SoH', color='r')
plt.plot(test_Y,  label='Predicted SoH', color='g')
plt.ylabel('SoH', fontsize = 15)
plt.xlabel('cycle', fontsize = 15)
plt.axhline(y=0.8, linestyle='--', color='k', label='age ending')
plt.title( " SOH Prediction", fontsize = 15)
plt.legend(loc='upper right')
plt.show()



# 反归一化并计算SOH
inv_pred_y = test_y_MinMax.inverse_transform(pred_y.reshape(-1, 1))
print(inv_pred_y)

# 下面内容做到容量计算SOH，使用原始数据——不加入可监测参数，使用可监测参数数据由于有SOH属性，故不需要下面的操作。
inv_pred_y = inv_pred_y / 2
df.iloc[:, 0] = df.iloc[:, 0] / 2       #df.iloc[:,0]表示df对象的所有第一列数据

# 画预测和真实值的对比图
plt.plot([x for x in range(train_size, 164)], inv_pred_y, color="red", label="pred")   # 使用原始数据——不加入可监测参数
# plt.plot([x for x in range(train_size, 50282)], inv_pred_y, color="red", label="pred")
plt.plot([x for x in range(167)], df.values[:, 0], color="blue", label="pred")   # 使用原始数据——不加入可监测参数
# plt.plot([x for x in range(50285)], df.values[:, 0], color="blue", label="pred")

plt.ylabel('锂电池SOH')
plt.xlabel('放电状态监测次数')
plt.legend(['SOH预测值', 'SOH真实值'], loc='best')
# 绘图
plt.title('B0005_CNN_SOH预测')
plt.savefig("SOH_CNN_预测.png", dpi=500, bbox_inches='tight')
# 反注释后，画出使用Adam后的运行结果，需要把原来的绘图代注释掉
'''
plt.title('B0005_CNN_Adam_SOH预测')
plt.savefig("B0005_CNN_Adam_SOH预测.png", dpi=500, bbox_inches='tight')
'''
plt.show()