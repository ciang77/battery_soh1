import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

'''
# # 生成随机数据
# # 读取CSV文件并创建pandas数据帧
# file_domain1 = 'data_source'
#
# data_domain1 = pd.read_csv(file_domain1)
#
# first_column1 = data_domain1.iloc[:, 0]  # 选择所有行的第一列数据
#
# # 绘制直方图
# plt.hist(first_column1, bins=30, edgecolor='black')  # 使用30个柱形，并设置柱形边界颜色为黑色
# plt.xlabel('Value')  # x轴标签
# plt.ylabel('Frequency')  # y轴标签
# plt.title('Histogram of Random Data')  # 图表标题
# plt.grid(False)  # 显示网格线
# plt.show()  # 显示图表
from scipy import stats

# 读取CSV文件并创建pandas数据帧
#file_domain1 = r'D:\pythonaddress\test\features\feature1_3.csv'
file_domain1 = r'D:\pythonaddress\test\test1_cnn\feature1_3.csv'
data_domain1 = pd.read_csv(file_domain1)
#first_column1 = data_domain1.iloc[:, 0]

# 使用Z-score标准化（标准化到均值为0，标准差为1）
#first_column1_normalized = (first_column1 - first_column1.mean()) / first_column1.std()
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data1 = scaler.fit_transform(data_domain1)
first_column1 = scaled_data1[:, 0]

file_domain2 = r'D:\pythonaddress\test\test1_cnn\feature3_3.csv'
data_domain2 = pd.read_csv(file_domain2)
#first_column2 = data_domain2.iloc[:, 0]
# 使用Z-score标准化（标准化到均值为0，标准差为1）
#first_column2_normalized = (first_column2 - first_column2.mean()) / first_column2.std()
scaled_data2 = scaler.fit_transform(data_domain2)
first_column2 = scaled_data2[:, 0]

# 使用Box-Cox变换或Yeo-Johnson变换使数据接近正态分布
# 这里使用Yeo-Johnson变换
# first_column1_normalized, fitted_lambda = stats.yeojohnson(first_column1_normalized)

# plt.figure(figsize=(8, 6))
#
# # Plot the histogram for the first dataset (blue color)
# plt.hist(first_column1, bins='auto', alpha=0.7, color='blue', label='Dataset 1')
#
# # Plot the histogram for the second dataset (orange color)
# plt.hist(first_column2, bins='auto', alpha=0.7, color='orange', label='Dataset 2')
#
# plt.title('Histogram of Z-score Normalized Data')
# plt.xlabel('Values')
# plt.ylabel('Frequency')
# plt.legend()  # Show legend with labels for each dataset
# plt.show()

sns.kdeplot(first_column1, shade=True)
plt.show()
'''


file_domain1 = r'firsttrain.csv'
data_domain1 = pd.read_csv(file_domain1)
scaled_data1 = MinMaxScaler(feature_range=(0, 1)).fit_transform(data_domain1)
first_column1 = scaled_data1[:, 0]

# 读取第二个数据域的特征
file_domain2 = r'firsttrain.csv'
data_domain2 = pd.read_csv(file_domain2)
scaled_data2 = MinMaxScaler(feature_range=(0, 1)).fit_transform(data_domain2)
first_column2 = scaled_data2[:, 0]

##########################下面只是一个曲线图，没有直方图##############################
# # 绘制特征密度图
# sns.kdeplot(first_column1, label='Domain 1', shade=True)
# sns.kdeplot(first_column2, label='Domain 2', shade=True)
#
# # 添加标签和标题
# plt.xlabel('Feature Value')
# plt.ylabel('Density')
# plt.title('Kernel Density Estimation of Features in Different Domains')
#
# # 显示图例
# plt.legend()
#
# # 显示图像
# plt.show()

##############################曲线图带着直方图##########################
# # 创建一个画布，包含一个子图
# plt.figure(figsize=(12, 5))
#
# # 绘制直方图
# # sns.histplot(first_column1, label='Domain 1', kde=False, color='blue', alpha=0.5)
# # sns.histplot(first_column2, label='Domain 2', kde=False, color='orange', alpha=0.5)
# sns.histplot(first_column1, label='Domain 1', kde=False)
# sns.histplot(first_column2, label='Domain 2', kde=False)
#
# # 绘制特征密度图
# sns.kdeplot(first_column1, label='Domain 1', shade=True)
# sns.kdeplot(first_column2, label='Domain 2', shade=True)
#
# plt.xlabel('Feature Value')
# plt.ylabel('Density/Count')  # 根据需要选择合适的y轴标签
# plt.title('Histogram and KDE of Features in Different Domains')
# plt.legend()
#
# # 显示图像
# plt.show()


# # 创建一个画布，包含两个子图，一行两列
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 绘制特征密度图
sns.kdeplot(first_column1, label='Domain 1', shade=True, ax=ax1, color='red')
sns.kdeplot(first_column2, label='Domain 2', shade=True, ax=ax1, color='blue')
ax1.set_xlabel('Feature Value')
ax1.set_ylabel('Density')
ax1.set_title('Kernel Density Estimation of Features in Different Domains')
ax1.legend()

# 绘制直方图
sns.histplot(first_column1, label='Domain 1', kde=False, ax=ax2, color='red')
sns.histplot(first_column2, label='Domain 2', kde=False, ax=ax2, color='blue')
ax2.set_xlabel('Feature Value')
ax2.set_ylabel('Count')
ax2.set_title('Histogram of Features in Different Domains')
ax2.legend()

# 调整子图之间的间隔
plt.tight_layout()

# 显示图像
plt.show()