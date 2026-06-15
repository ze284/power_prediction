# 导入需要的工具包
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ---------------------- 1. 读取数据集 ----------------------
# 文件路径就是当前文件夹下的用电数据文件
file_path = "household_power_consumption.txt"
# 读取txt数据，分隔符是分号
df = pd.read_csv(file_path, sep=';', low_memory=False)

# 打印前5行数据，看看数据长什么样
print("数据前5行：")
print(df.head())

# ---------------------- 2. 简单数据清洗 ----------------------
# 把问号(缺失值)替换成空值
df.replace('?', np.nan, inplace=True)
# 删除有缺失值的行
df.dropna(inplace=True)

# 我们只预测【总有功功率】，选取这一列作为预测目标
data = df['Global_active_power'].values
# 转为浮点类型
data = data.astype('float32')

# ---------------------- 3. 数据归一化（模型训练必备） ----------------------
# 把数据缩放到 0~1 之间，提升模型效果
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data.reshape(-1, 1))

print("数据预处理完成，数据总长度：", len(data_scaled))