import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. 读取并预处理数据（复用前面逻辑）
file_path = "household_power_consumption.txt"
df = pd.read_csv(file_path, sep=';', low_memory=False)
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)
data = df['Global_active_power'].values.astype('float32')

# 归一化
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data.reshape(-1, 1))

# ---------------------- 构造时序样本 ----------------------
# 用前 24 个时刻的数据，预测下1个时刻用电量（模拟24小时周期）
time_step = 24
X, y = [], []

for i in range(time_step, len(data_scaled)):
    X.append(data_scaled[i-time_step:i, 0])
    y.append(data_scaled[i, 0])

# 转为模型需要的数组格式
X, y = np.array(X), np.array(y)

# ---------------------- 划分训练集、测试集 ----------------------
# 前80%当训练数据，后20%当测试数据
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 适配PyTorch输入格式 (样本数, 时间步, 特征数)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

print("训练集形状：", X_train.shape)
print("测试集形状：", X_test.shape)