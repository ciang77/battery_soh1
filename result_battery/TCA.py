import math
import numpy as np
import scipy.io
import scipy.linalg
import sklearn.metrics
from pandas import read_csv
from sklearn.preprocessing import MinMaxScaler
import pandas as pd



dyj5 = pd.read_csv('D:/desktop/dyj5.csv')
dyj5 =dyj5.T
#dyj5=dyj5['Time']
#dyj5=dyj5.values.reshape(-1, 1)
dyj7 = pd.read_csv('D:/desktop/dyj7.csv')
dyj7 =dyj7.T

#dyj7=dyj7['Time']
#dyj7=dyj7.values.reshape(-1, 1)

def kernel(ker, X1, X2, gamma):
    K = None
    if not ker or ker == 'primal':
        K = X1
    elif ker == 'linear':
        if X2 is not None:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T, np.asarray(X2).T)
        else:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T)
    elif ker == 'rbf':
        if X2 is not None:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, np.asarray(X2).T, gamma)
        else:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, None, gamma)
    return K

class TCA:
    def __init__(self, kernel_type='primal', dim=30, lamb=1, gamma=1):
        '''
        Init func
        :param kernel_type: kernel, values: 'primal' | 'linear' | 'rbf'
        :param dim: dimension after transfer
        :param lamb: lambda value in equation
        :param gamma: kernel bandwidth for rbf kernel
        '''
        self.kernel_type = kernel_type
        self.dim = dim
        self.lamb = lamb
        self.gamma = gamma

    def fit(self, Xs, Xt):
        '''
        Transform Xs and Xt
        :param Xs: ns * n_feature, source feature
        :param Xt: nt * n_feature, target feature
        :return: Xs_new and Xt_new after TCA
        '''

        X = np.hstack((Xs.T, Xt.T))
        X /= np.linalg.norm(X, axis=0)
        # count = 0
        # for i in range(0, len(X)):
        #     for j in range(0, len(X[0])):
        #         count = count + 1
        #         if (math.isnan(X[i][j])):
        #             X[i][j] = 0
        m, n = X.shape
        ns, nt = len(Xs), len(Xt)
        e = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))
        M = e * e.T
        M = M / np.linalg.norm(M, 'fro')
        H = np.eye(n) - 1 / n * np.ones((n, n))
        K = kernel(self.kernel_type, X, None, gamma=self.gamma)
        n_eye = m if self.kernel_type == 'primal' else n
        a, b = np.linalg.multi_dot([K, M, K.T]) + self.lamb * np.eye(n_eye), np.linalg.multi_dot([K, H, K.T])
        w, V = scipy.linalg.eig(a, b)
        ind = np.argsort(w)
        A = V[:, ind[:self.dim]]
        Z = np.dot(A.T, K)
        Z /= np.linalg.norm(Z, axis=0)

        Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T
        return Xs_new, Xt_new

tca = TCA(kernel_type='linear', dim=1, lamb=5)
#data_source = read_csv('IEEE_feature_2375_10', header=0, index_col=0, squeeze=True)
#data_target = read_csv('3_3_feature', header=0, index_col=0, squeeze=True)

data_source = np.array(dyj7)
data_target = np.array(dyj5)

scaler_1 = MinMaxScaler(feature_range=(0,1))
scaler_2 = MinMaxScaler(feature_range=(0,1))#fit_transform(np_data_target)

scaled_data_source = scaler_1.fit_transform(data_source)
scaled_data_target = scaler_2.fit_transform(data_target)


print(scaled_data_source.shape)
print(scaled_data_target.shape)

Xs_new, Xt_new = tca.fit(scaled_data_source,scaled_data_target)  #  括号里面，左源域，右目标域



y_hat = pd.DataFrame(Xs_new)
y_hat.to_csv('IEEE_data_source')

y_hat = pd.DataFrame(Xt_new)
y_hat.to_csv('IEEE_data_target')

