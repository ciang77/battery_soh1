import torch_geometric
from args import AGATBD_args_parser
import os
from itertools import chain
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from tqdm import tqdm
import streamlit as st
import pandas as pd
from io import StringIO
import csv
import numpy as np
from torch_geometric.data import Data
from funs import predicting, get_model_list
import pyperclip
import torch
from torch import nn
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


args = AGATBD_args_parser()
### 数据集构建
def process(args, dataset, batch_size, step_size, shuffle):
    print("Dataset length:", len(dataset))
    # 这边不用理################################
    edge_index = [[], []]
    edge_index = torch.tensor([[0, 0, 1, 1, 2, 3, 3],
                            [1, 3, 0, 3, 3, 0, 2]])
    edge_index = torch.LongTensor(edge_index)
    #print(edge_index)
    ######################################################

    seq = []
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
        for j in range(len(dataset[0])):
            train_label = []
            for k in range(i + args.seq_len, i + args.seq_len + 1):
                train_label.append(dataset[k][j])
            train_labels.append(train_label)
        # tensor
        train_seq = torch.FloatTensor(train_seq)
        train_labels = torch.FloatTensor(train_labels)
        print(train_seq.shape, train_labels.shape)  # 8 4, 4 1

        # 此处可利用train_seq创建动态的邻接矩阵
        temp = Data(x=train_seq.T, y=train_labels, edge_index=edge_index)
        #print(temp)
        graphs.append(temp)
    train = graphs[:int(len(graphs) * 0.8)]
    test = graphs[int(len(graphs) * 0.8):len(graphs)]
    train_data = torch_geometric.loader.DataLoader(train, batch_size=batch_size,
                                                   shuffle=shuffle, drop_last=False)
    test_data = torch_geometric.loader.DataLoader(test, batch_size=batch_size,
                                                  shuffle=shuffle, drop_last=False)
    total_data = torch_geometric.loader.DataLoader(graphs, batch_size=batch_size,
                                                   shuffle=shuffle, drop_last=False)
    return train_data, test_data, graphs, total_data

def pre_process(data):
    # print(data)   # [4,168]
    node_feas = torch.tensor(np.array(data)).float()
    data=data.to_numpy()
    # print(data)   # data (4, 168)
    data = list(map(list, zip(*data)))  # 二维列表转置

    # print(np.array(data).shape)                           # data (168, 4)
    # print(type(data))                     # list
    # print(np.array(data).shape)

    # print('划分数据集')
    # train = data[:int(len(data) * 0.8)]
    # print(np.array(train).shape)            # (100, 4)
    # print(len(train))
    # print(train)
    # val = data[int(len(data) * 0.6):int(len(data) * 0.8)]  # 34 4
    # test = data[int(len(data) * 0.8):len(data)]
    # print(np.array(test).shape)            # (34, 4)

    # print(node_feas.T.shape)

    return node_feas, data

data=pd.read_csv('D:/pycharm/AGATAD/my_data_NASA.csv',header=None)
'''
plt.figure(figsize=(8, 6))
plt.plot(data.iloc[0], '#EE2928', label='tj15')
plt.plot(data.iloc[1], 'g', label='2')
plt.plot(data.iloc[2], 'b', label='3')
plt.plot(data.iloc[3], 'k', label='4')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()
'''
node_feas, data1 = pre_process(data)

train_data, test_data, graphs, total_data = process(args,data1, batch_size=args.batch_size, step_size=1, shuffle=False)

import pandas as pd


### 模型构建
class GAT(torch.nn.Module):
    def __init__(self, in_feats, h_feats, out_feats):
        super(GAT, self).__init__()
        self.conv1 = GATConv(in_feats, h_feats, heads=args.heads, concat=False, dropout=args.dropout)  #in_feats是输入特征数，h_feats是输出特征数，heads是多头注意机制，negative_slope是leakyRELU的参数，默认0.2
        self.conv2 = GATConv(h_feats, out_feats, heads=args.heads, concat=False, dropout=args.dropout)   #    concat如果是 False，多头注意机制就是平均而不是拼接
    def forward(self, x, edge_index, edge_weight=None):
        x = F.elu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return x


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


class AGATBD(nn.Module):
    def __init__(self, args):
        super(AGATBD, self).__init__()
        self.args = args
        self.num_nodes = args.input_size
        self.out_feats = args.out_feats
        self.embedding_dim = 100
        self.hidden_size = args.hidden_size
        self.dim_fc = (args.data_len - 18) * 16
        self.conv1 = torch.nn.Conv1d(1, 8, 10, stride=1)  # .to(device)
        self.conv2 = torch.nn.Conv1d(8, 16, 10, stride=1)  # .to(device)
        self.fc = torch.nn.Linear(self.dim_fc, self.embedding_dim)
        self.bn1 = torch.nn.BatchNorm1d(8)
        self.bn2 = torch.nn.BatchNorm1d(16)
        self.bn3 = torch.nn.BatchNorm1d(self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)

        self.gat = GAT(in_feats=args.seq_len, h_feats=args.h_feats, out_feats=self.out_feats)
        #self.gat = GAT_Encoder(input_dim=args.seq_len, hid_dim=32, gnn_embed_dim=128, dropout=0.5, heads=4)
        self.lstm = nn.GRU(input_size=args.input_size, hidden_size=self.hidden_size,
                            num_layers=args.num_layers, batch_first=True, dropout=args.dropout)
        #self.conv = torch.nn.Conv1d(1, 4, 10, stride=1)  # .to(device)
        self.fcs = nn.ModuleList()
        for k in range(args.input_size):    # 原模型的全连接层
            self.fcs.append(nn.Sequential(
                nn.Linear(self.out_feats + self.hidden_size, (self.out_feats + self.hidden_size) // 2),
                nn.ReLU(),
                nn.Linear((self.out_feats + self.hidden_size) // 2, args.output_size)
            ))

        def encode_onehot(labels):
            classes = set(labels)
            classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                            enumerate(classes)}
            labels_onehot = np.array(list(map(classes_dict.get, labels)),
                                     dtype=np.int32)
            return labels_onehot
        # Generate off-diagonal interaction graph
        off_diag = np.ones([4, 4])
        rel_rec = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)
        rel_send = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)
        self.rel_rec = torch.FloatTensor(rel_rec).to(args.device)
        self.rel_send = torch.FloatTensor(rel_send).to(args.device)

    def forward(self, data, node_feas):
        # 最优图提取器
        # node_feas是原始训练数据，如果共n个电池，每个电池容量长度为l，则node_feas维度为(n, int(0.8*l))
        node_feas = node_feas.to(self.args.device)
        x = node_feas.view(self.num_nodes, 1, -1)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn2(x)
        x = x.view(self.num_nodes, -1)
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
        indices = np.vstack((adj.row, adj.col))  # 我们真正需要的coo形式
        edge_index = torch.LongTensor(indices).to(self.args.device)  # PyG框架需要的coo形式

        # 空间、时间特征提取器和时空特征融合器
        # x是处理好的训练数据
        x, batch = data.x, data.batch      # x (batch_size*num_nodes , seq_len)

        batch_size = torch.max(batch).item() + 1
        x = self.gat(x, edge_index)
       # print(x.shape)   # # x (batch_size*num_nodes , out_feas)
        batch_list = batch.cpu().numpy()
        # split
        xs = [[] for k in range(batch_size)]
        ys = [[] for k in range(batch_size)]
        for k in range(x.shape[0]):
            xs[batch_list[k]].append(x[k, :])
            ys[batch_list[k]].append(data.y[k, :])

        xs = [torch.stack(x, dim=0) for x in xs]
        ys = [torch.stack(x, dim=0) for x in ys]
        x = torch.stack(xs, dim=0)
        y = torch.stack(ys, dim=0)
        print(x.shape, y.shape)  #    (batchsize, 4, out_feas)  / (batchsize, 4, 1)
        gat_output = x
        x = x.permute(0, 2, 1)   #     (batchsize, out_feas, 4)
        x, _ = self.lstm(x)
        # print(x.shape)      #    (batchsize, out_feas, hiddensize)
        x = x[:, -1, :]
        # print(x.shape)      # 4, 128                    (batchsize, hiddensize)

        # 特征融合模块
        fuse = [[] for i in range(self.num_nodes)]
        gat_output = gat_output.permute(1, 0, 2)       # (4， batchsize, out_feas)

        for i in range(args.input_size):
            fuse[i] = torch.cat((gat_output[i], x), dim=1)
            fuse.append(torch.cat((gat_output[i][0], x[0]), dim=0))
        # print(fuse[0].shape)     # 一个列表，四个元素，每个元素是(batchsize, (out_feas + hidden_size)), 第N个元素是第N个变量和全部经过GRU的输出相拼接而成
        preds = []
        for i, fc in enumerate(self.fcs):
            preds.append(fc(fuse[i]))
        pred = torch.stack(preds, dim=0)
        pred = pred.permute(1, 0, 2)
        return pred, y

### 模型训练

def train(args, train_data, node_feas):
    model = AGATBD(args).to(args.device)
    model.train()
    loss_function_1 = nn.MSELoss().to(args.device)
    loss_function_2 = nn.L1Loss().to(args.device)
    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                    momentum=0.9, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    # training
    loss = []
    for epoch in tqdm(range(args.epoch), desc='Training'):
        train_loss = []
        epoch_loss = 0
        for graph in train_data:
            graph = graph.to(args.device)
            preds, labels = model(graph, node_feas)
            total_loss = loss_function_1(preds, labels) + loss_function_2(preds, labels)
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
    return ys, preds, mses, rmses, maes, mapes


ys, preds, mses, rmses, maes, mapes = test(args, test_data, node_feas)

plt.figure(figsize=(8, 6))
plt.plot(preds[0, :], '#EE2928', label='tj15')
plt.plot(ys[0, :], '#A55BA4', label='tj16')
plt.ylabel('SOH(%)', fontsize=20)
plt.xlabel('Cycle Num', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(loc='lower left', fontsize=20, framealpha=0, handlelength=1, handleheight=1)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.show()