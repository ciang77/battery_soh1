import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import statsmodels.api as sm
from keras.layers import Dense, Flatten, Conv1D, LeakyReLU, Input
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from keras.callbacks import EarlyStopping
import keras.backend as K
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Input, Dense, LSTM, Dropout, Bidirectional, Multiply
from keras.models import Model
from keras.layers import Multiply
from keras.layers.core import *
from keras.models import *
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
plt.rcParams['font.family'] = 'Times New Roman'


channel1=pd.read_csv('D:/desktop/lab_data/ch1.csv', encoding='gbk')
# channel2=pd.read_csv('D:/desktop/ch2.csv', encoding='gbk')
channel3=pd.read_csv('D:/desktop/lab_data/ch3.csv', encoding='gbk')
# channel4=pd.read_csv('D:/desktop/ch4.csv', encoding='gbk')
# channel5=pd.read_csv('D:/desktop/ch5.csv', encoding='gbk')
channel6=pd.read_csv('D:/desktop/lab_data/ch6.csv', encoding='gbk')
channel7=pd.read_csv('D:/desktop/lab_data/ch7.csv', encoding='gbk')
channel8=pd.read_csv('D:/desktop/lab_data/ch8.csv', encoding='gbk')


cap1=channel1[channel1['电流(A)']!=0]
cap1 = cap1.reset_index(drop=True)
result1 = cap1.groupby('循环号').last().reset_index()
capacity1=result1.iloc[:, 8]
capacity1=capacity1.head(499)
first_element1 = capacity1.iloc[0]
soh1 = (capacity1 / first_element1)

cap3=channel3[channel3['电流(A)']!=0]
cap3 = cap3.reset_index(drop=True)
result3 = cap3.groupby('循环号').last().reset_index()
capacity3=result3.iloc[:, 8]
capacity3=capacity3.head(499)
first_element3 = capacity3.iloc[0]
soh2 = (capacity3 / first_element3)


cap6=channel6[channel6['电流(A)']!=0]
cap6 = cap6.reset_index(drop=True)
result6 = cap6.groupby('循环号').last().reset_index()
capacity6=result6.iloc[:, 8]
capacity6=capacity6.head(392)
first_element6 = capacity6.iloc[0]
soh3 = (capacity6 / first_element6)


cap8=channel8[channel8['电流(A)']!=0]
cap8 = cap8.reset_index(drop=True)
result8 = cap8.groupby('循环号').last().reset_index()
capacity8=result8.iloc[:, 8]
capacity8=capacity8.head(386)
first_element8 = capacity8.iloc[0]
soh4 = (capacity8 / first_element8)


plt.figure(figsize=(8, 6))

plt.plot(capacity1, '#EE2928', label='A1', linewidth=2)

plt.plot(capacity3, '#64C9D4', label='A2', linewidth=2)

plt.plot(capacity6, '#6DBD44', label='A3', linewidth=2)

plt.ylabel('Capacity', fontsize=20)
plt.xlabel('Cycle ', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='upper right',  fontsize = 20,framealpha=0,handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig('D:/desktop/lab_capccity.svg', dpi=300, bbox_inches='tight')
plt.show()




selected_columns = [1,4,5,6,7,8]
cvt1 = cap1.iloc[:, selected_columns]
cvt2 = cap3.iloc[:, selected_columns]
cvt3 = cap6.iloc[:, selected_columns]
cvt4 = cap8.iloc[:, selected_columns]

v1= cvt1[(cvt1['电流(A)'] > 0)]
v2= cvt2[(cvt2['电流(A)'] > 0)]
v3= cvt3[(cvt3['电流(A)'] > 0)]
v4= cvt4[ (cvt4['电流(A)'] > 0)]


def time_to_seconds(time_str):
    hours, minutes, seconds = map(int, time_str.split(':'))
    return hours * 3600 + minutes * 60 + seconds

# 获取第三列 (time列)
time_column = v1.iloc[:, 1]
seconds_column = time_column.apply(time_to_seconds)
v1.iloc[:, 1] = seconds_column

time_column2 = v2.iloc[:, 1]
seconds_column2 = time_column2.apply(time_to_seconds)
v2.iloc[:, 1] = seconds_column2

time_column3 = v3.iloc[:, 1]
seconds_column3 = time_column3.apply(time_to_seconds)
v3.iloc[:, 1] = seconds_column3

time_column4 = v4.iloc[:, 1]
seconds_column4 = time_column4.apply(time_to_seconds)
v4.iloc[:, 1] = seconds_column4



last_v1 = v1.groupby('循环号').last().reset_index()
last_vt1= last_v1.iloc[:,1]

last_v2 = v2.groupby('循环号').last().reset_index()
last_vt2= last_v2.iloc[:,1]

last_v3 = v3.groupby('循环号').last().reset_index()
last_vt3= last_v3.iloc[:,1]

last_v4 = v4.groupby('循环号').last().reset_index()
last_vt4= last_v4.iloc[:,1]

'''
plt.figure(figsize=(8, 6))
plt.plot(last_vt1, '#6DBD44', label='A1', linewidth=2)
plt.plot(last_vt2, '#64C9D4', label='A3', linewidth=2)
plt.plot(last_vt3, '#EE2928', label='A6', linewidth=2)
plt.plot(last_vt4, '#A55BA4', label='A8', linewidth=2)

plt.ylabel('dyj', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.show()
'''
pearson_corr1 = last_vt1.corr(soh1)
print("等压降时间：", pearson_corr1)

pearson_corr2 = last_vt2.corr(soh2)
print("等压降时间：", pearson_corr2)

import torch_geometric

from itertools import chain

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import pandas as pd
from torch_geometric.data import Data

from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import os
import time
from models_new import AGATBD
import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, GATv2Conv
from args import AGATBD_args_parser
from torch_geometric.nn import global_mean_pool
import argparse
import pandas as pd

from sklearn.metrics import mean_squared_error


import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.init as init
plt.rc('font', family='Times New Roman')


args = AGATBD_args_parser()

### 数据预处理
def pre_process(data):
    # print(data)   # [4,168]
    node_feas = torch.tensor(np.array(data)).float()
    data=data.to_numpy()

    data = list(map(list, zip(*data)))  # 二维列表转置
    return node_feas, data

def process(args, dataset, labels, batch_size, step_size, shuffle):


    # 这边不用理################################
    edge_index = [[], []]
    edge_index = torch.tensor([[0, 0, 1, 1, 2, 3, 3],
                               [1, 3, 0, 3, 3, 0, 2]])
    edge_index = torch.LongTensor(edge_index)
    ######################################################

    graphs = []
    for i in tqdm(range(0, len(dataset) - args.seq_len - 1, step_size)):
        train_seq = []
        # print('get_data的seq_len:{}'.format(args.seq_len))
        # print('get_data的batchsize:{}'.format(batch_size))
        for j in range(i, i + args.seq_len):
            x = []
            for c in range(len(dataset[0])):  # 前8个时刻的所有变量
                x.append(dataset[j][c])
            train_seq.append(x)
        # 下1个时刻的所有变量
        train_labels = []
        for j in range(len(labels[0])):
            train_label = []
            for k in range(i + args.seq_len, i + args.seq_len + 1):
                train_label.append(labels[k][j])
            train_labels.append(train_label)

        # tensor 转换
        train_seq = torch.FloatTensor(train_seq)
        train_labels = torch.FloatTensor(train_labels)  # 标签形状应为 (num_features,)


        # 创建图数据对象
        temp = Data(x=train_seq.T, y=train_labels, edge_index=edge_index)
        # print(temp)
        graphs.append(temp)

    # 划分训练和测试数据
    train = graphs

    # 创建数据加载器
    train_data = torch_geometric.loader.DataLoader(train, batch_size=batch_size,
                                                   shuffle=shuffle, drop_last=False)
    total_data = torch_geometric.loader.DataLoader(graphs, batch_size=batch_size,
                                                   shuffle=shuffle, drop_last=False)

    return train_data, graphs, total_data


### 读取数据

SOH = pd.concat([soh1,soh1, soh1], axis=1)
feature=pd.concat([last_vt1,last_vt1,last_vt1], axis=1)
feature.columns = range(feature.shape[1])
SOH.columns = range(SOH.shape[1])


SOH=SOH.T
feature=feature.T
node_feas, data1 = pre_process(feature)
node_feas1, data2 = pre_process(SOH)

train_data,  graphs, total_data = process(args,data1,data2, batch_size=args.batch_size, step_size=1, shuffle=False)


SOH2 = pd.concat([soh3,soh3, soh3], axis=1)
feature2=pd.concat([last_vt3,last_vt3,last_vt3,], axis=1)
feature2.columns = range(feature2.shape[1])
SOH2.columns = range(SOH2.shape[1])


SOH2=SOH2.T
feature2=feature2.T
node_feas2, data3 = pre_process(feature2)
node_feas3, data4 = pre_process(SOH2)

test_data, graphs2, total_data2 = process(args,data3,data4, batch_size=args.batch_size, step_size=1, shuffle=False)


### 模型构建



def sample_gumbel(shape, eps=1e-20):
    U = torch.rand(shape).to(args.device)
    return -torch.autograd.Variable(torch.log(-torch.log(U + eps) + eps))

def gumbel_softmax_sample(logits, temperature, eps=1e-10):
    sample = sample_gumbel(logits.size(), eps=eps)
    y = logits + sample
    return F.softmax(y / temperature, dim=-1)

def gumbel_softmax(logits, temperature, hard=False, eps=1e-10):
  """Sample from the Gumbel-Softmax distribution and optionally discretize.
  Args:
    logits: [batch_size, n_class] unnormalized log-probs
    temperature: non-negative scalar
    hard: if True, take argmax, but differentiate w.r.t. soft sample y
  Returns:
    [batch_size, n_class] sample from the Gumbel-Softmax distribution.
    If hard=True, then the returned sample will be one-hot, otherwise it will
    be a probabilitiy distribution that sums to 1 across classes
  """
  y_soft = gumbel_softmax_sample(logits, temperature=temperature, eps=eps)
  if hard:
      shape = logits.size()
      _, k = y_soft.data.max(-1)
      y_hard = torch.zeros(*shape).to(args.device)
      y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
      y = torch.autograd.Variable(y_hard - y_soft.data) + y_soft
  else:
      y = y_soft
  return y
class GAT(torch.nn.Module):
    def __init__(self, in_feats, h_feats, out_feats):
        super(GAT, self).__init__()
        self.conv1 = GATConv(in_feats, h_feats, heads=args.heads, concat=False, dropout=args.dropout)
        self.conv2 = GATConv(h_feats, out_feats, heads=args.heads, concat=False, dropout=args.dropout)

    def forward(self, x, edge_index, edge_weight=None):
        # 获取第一个卷积层的注意力权重
        x, attn_weights1 = self.conv1(x, edge_index, return_attention_weights=True)
        #print('weight1',attn_weights1)
        x = F.elu(x)
        # 获取第二个卷积层的注意力权重
        x, attn_weights2 = self.conv2(x, edge_index, return_attention_weights=True)
        #print('weight2', attn_weights2)
        return x


class AGATBD(nn.Module):
    def __init__(self, args):
        super(AGATBD, self).__init__()
        self.args = args
        self.num_nodes = args.input_size
        self.out_feats = args.out_feats
        self.embedding_dim = 100
        self.hidden_size = args.hidden_size
        self.conv1 = torch.nn.Conv1d(1, 8, 10, stride=1)
        self.conv2 = torch.nn.Conv1d(8, 16, 10, stride=1)
        self.pool = nn.AdaptiveAvgPool1d(1)  # Global pooling to adapt to variable input sizes
        self.fc = nn.Linear(16, self.embedding_dim)  # Adapt input size for the fully connected layer
        self.bn1 = nn.BatchNorm1d(8)
        self.bn2 = nn.BatchNorm1d(16)
        self.bn3 = nn.BatchNorm1d(self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)

        self.gat = GAT(in_feats=args.seq_len, h_feats=args.h_feats, out_feats=self.out_feats)
        self.lstm = nn.GRU(input_size=args.input_size, hidden_size=self.hidden_size,
                           num_layers=args.num_layers, batch_first=True, dropout=args.dropout)
        self.fcs = nn.ModuleList()
        for k in range(args.input_size):
            self.fcs.append(nn.Sequential(
                nn.Linear(self.out_feats + self.hidden_size, (self.out_feats + self.hidden_size) // 2),
                nn.ReLU(),
                nn.Linear((self.out_feats + self.hidden_size) // 2, args.output_size)
            ))

        def encode_onehot(labels):
            classes = set(labels)
            classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
            labels_onehot = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
            return labels_onehot

        off_diag = np.ones([3, 3])
        rel_rec = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)
        rel_send = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)
        self.rel_rec = torch.FloatTensor(rel_rec).to(args.device)
        self.rel_send = torch.FloatTensor(rel_send).to(args.device)

    def forward(self, data, node_feas):
        node_feas = node_feas.to(self.args.device)
        x = node_feas.view(self.num_nodes, 1, -1)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn2(x)

        x = self.pool(x)  # Apply global pooling
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = F.relu(x)
        x = self.bn3(x)

        receivers = torch.matmul(self.rel_rec, x)
        senders = torch.matmul(self.rel_send, x)
        x = torch.cat([senders, receivers], dim=1)
        x = torch.relu(self.fc_out(x))
        x = self.fc_cat(x)

        adj = gumbel_softmax(x, temperature=0.5, hard=True)
        adj = adj[:, 0].clone().reshape(self.num_nodes, -1)
        mask = torch.eye(self.num_nodes, self.num_nodes).bool().to(self.args.device)
        adj.masked_fill_(mask, 0)
        adj = sp.coo_matrix(adj.cpu().detach())
        indices = np.vstack((adj.row, adj.col))
        edge_index = torch.LongTensor(indices).to(self.args.device)

        x, batch = data.x, data.batch
        batch_size = torch.max(batch).item() + 1
        x = self.gat(x, edge_index)
        batch_list = batch.cpu().numpy()

        xs = [[] for k in range(batch_size)]
        ys = [[] for k in range(batch_size)]
        for k in range(x.shape[0]):
            xs[batch_list[k]].append(x[k, :])
            ys[batch_list[k]].append(data.y[k, :])

        xs = [torch.stack(x, dim=0) for x in xs]
        ys = [torch.stack(x, dim=0) for x in ys]
        x = torch.stack(xs, dim=0)
        y = torch.stack(ys, dim=0)

        gat_output = x
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = x[:, -1, :]

        fuse = [[] for i in range(self.num_nodes)]
        gat_output = gat_output.permute(1, 0, 2)
        for i in range(self.args.input_size):
            fuse[i] = torch.cat((gat_output[i], x), dim=1)
            fuse.append(torch.cat((gat_output[i][0], x[0]), dim=0))

        preds = []
        for i, fc in enumerate(self.fcs):
            preds.append(fc(fuse[i]))
        pred = torch.stack(preds, dim=0)
        pred = pred.permute(1, 0, 2)
        return pred, y


### 模型训练
def wasserstein_distance(pred, target):
    pred_sorted, _ = torch.sort(pred, dim=0)
    target_sorted, _ = torch.sort(target, dim=0)
    return torch.mean(torch.abs(pred_sorted - target_sorted))

loss_function_1 = nn.MSELoss().to(args.device)
loss_function_2 = nn.L1Loss().to(args.device)


# 2_1
alpha=0.8
learning_rate=0.0004
epoch1=100


def train(args, train_data, node_feas):
    model = AGATBD(args).to(args.device)
    model.train()

    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                     weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,
                                    momentum=0.9, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    # training
    loss = []
    for epoch in tqdm(range(epoch1)):
        train_loss = []
        epoch_loss = 0
        for graph in train_data:
            graph = graph.to(args.device)
            preds, labels = model(graph, node_feas)
            total_loss = alpha*wasserstein_distance(preds, labels)+ loss_function_2(preds, labels)
            epoch_loss = epoch_loss + total_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            train_loss.append(total_loss.item())
        loss.append(epoch_loss / len(train_data))
        scheduler.step()
        tqdm.write("epoch {:03d} train_loss {:.8f}".format(epoch, np.mean(train_loss)))

    return  model

fine=train(args, train_data, node_feas)


import numpy as np
### 模型测试
def get_mape(x, y):
    x = np.array(x)
    y = np.array(y)
    # Avoid division by zero
    nonzero_mask = x != 0
    return np.mean(np.abs((x[nonzero_mask] - y[nonzero_mask]) / x[nonzero_mask]))
def get_r2(y, pred):
    return r2_score(y, pred)
def get_mae(y, pred):
    return mean_absolute_error(y, pred)
def get_mse(y, pred):
    return mean_squared_error(y, pred)
def get_rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))

@torch.no_grad()
def test(args, test_data, node_feas,):
    model = fine.to(args.device)
    model.eval()
    print('predicting...')
    ys = [[] for i in range(args.input_size)]
    preds = [[] for i in range(args.input_size)]
    for graph in tqdm(test_data):
        graph = graph.to(args.device)
        _pred, targets= model(graph, node_feas)     #
        targets = np.array(targets.data.tolist())  # (batch_size, n_outputs, pred_step_size)

        for i in range(args.input_size):
            target = targets[:, i, :]
            target = list(chain.from_iterable(target))
            ys[i].extend(target)
        for i in range(args.input_size):
            pred = _pred[:, i, :]
            pred = list(chain.from_iterable(pred.data.tolist()))
            preds[i].extend(pred)
    ys, preds = np.array(ys), np.array(preds)
    mses, rmses, maes, mapes = [], [], [], []
    for ind, (y, pred) in enumerate(zip(ys, preds), 0):
        print('--------------------------------')
        print('第', str(ind), '个电池:')
        print(len(y))
        mses.append(get_mse(y, pred))
        rmses.append(get_rmse(y, pred))
        maes.append(get_mae(y, pred))
        mapes.append(get_mape(y, pred))
        print('rmse:', get_rmse(y, pred))
        print('mae:', get_mae(y, pred))
        print('mape:', get_mape(y, pred))
    return ys, preds, mses, rmses, maes, mapes

ys, preds, mses, rmses, maes, mapes = test(args, test_data, node_feas2)



plt.figure(figsize=(8, 6))
plt.plot(preds[0, :], '#EE2928', label='Prediction')
plt.plot(ys[0, :], '#A55BA4', label='Actual')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(preds[1, :], '#EE2928', label='Prediction')
plt.plot(ys[1, :], '#A55BA4', label='Actual')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(preds[2, :], '#EE2928', label='Prediction')
plt.plot(ys[2, :], '#A55BA4', label='Actual')
plt.ylabel('SOH', fontsize=20)
plt.xlabel('Cycle Number', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()

ys=ys.T
act8=ys[:,0]
#np.savetxt('D:/desktop/DA_GATGRU/lab/A1_A3/act1.csv', act8, delimiter=',', fmt='%f')

import numpy as np
import pandas as pd
import os


def save_target_outputs_to_csv(preds, lr, alpha, maes, filename):
    # Transpose preds to save as columns
    df_preds = pd.DataFrame(preds.T, columns=[f'Prediction_{i + 1}' for i in range(preds.shape[0])])

    # Check if maes is a list with a single value
    if isinstance(maes, list) and len(maes) == 1:
        maes = maes[0]  # Extract the single value

    # Convert maes to a DataFrame
    # If maes is a single value, create a DataFrame with that value repeated
    if isinstance(maes, (int, float)):
        maes = [maes] * len(df_preds)
    df_maes = pd.DataFrame(maes, columns=['MAE'])

    # Concatenate df_preds with df_maes
    df_preds = pd.concat([df_preds, df_maes], axis=1)

    # Add the learning rate and alpha as additional columns
    df_preds['Learning Rate'] = lr
    df_preds['Alpha'] = alpha

    # Check if file exists
    if os.path.exists(filename):
        path, ext = os.path.splitext(filename)
        dir_name, file_name = os.path.split(path)

        # Create a new filename by adding a suffix
        i = 1
        new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")
        while os.path.exists(new_filename):
            i += 1
            new_filename = os.path.join(dir_name, f"{file_name}_{i}{ext}")

        # Save to the new file
        df_preds.to_csv(new_filename, index=False)
    else:
        # If file doesn't exist, create a new file and save the data
        df_preds.to_csv(filename, index=False)

save_target_outputs_to_csv(preds, learning_rate, alpha,maes, 'D:/desktop/DA_GATGRU/lab/A1_A3/A1_A3.csv')



