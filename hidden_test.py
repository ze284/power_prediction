import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import plotly.graph_objects as go
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 复用数据加载代码
file_path = "household_power_consumption.txt"
df = pd.read_csv(file_path, sep=';', low_memory=False)
df.replace('?', np.nan, inplace=True)
df.dropna(inplace=True)
data = df['Global_active_power'].values.astype('float32')

scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data.reshape(-1, 1))

time_step = 24
X, y = [], []
for i in range(time_step, len(data_scaled)):
    X.append(data_scaled[i-time_step:i, 0])
    y.append(data_scaled[i, 0])
X, y = np.array(X), np.array(y)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# 转为PyTorch张量 + 裁剪数据，解决内存溢出
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# 只取少量样本训练+测试，彻底解决内存不足
X_train = X_train[:8000]
y_train = y_train[:8000]
X_test = X_test[:2000]
y_test = y_test[:2000]

# 模型定义
class RNN_Model(nn.Module):
    def __init__(self, hidden_size, model_type="LSTM"):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

# 测试不同 hidden_size
hidden_list = [8, 16, 32, 64, 128]
delay_list = []
loss_list = []

criterion = nn.MSELoss()

for hs in hidden_list:
    model = RNN_Model(hs)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # 减少训练轮数，提速
    for epoch in range(8):
        optimizer.zero_grad()
        pred = model(X_train)
        loss = criterion(pred.squeeze(), y_train)
        loss.backward()
        optimizer.step()
    # 测延迟
    model.eval()
    s = time.time()
    with torch.no_grad():
        test_pred = model(X_test)
    t = time.time() - s
    test_loss = criterion(test_pred.squeeze(), y_test).item()
    
    delay_list.append(t)
    loss_list.append(test_loss)
    print(f"HiddenSize={hs} | 推理延迟={t:.4f}s | 测试损失={test_loss:.6f}")

# 绘图：HiddenSize - 延迟 曲线（浏览器展示）
fig = go.Figure()
fig.add_trace(go.Scatter(x=hidden_list, y=delay_list, mode="lines+markers", name="推理延迟"))
fig.update_layout(title="不同Hidden Size对应的推理延迟", xaxis_title="Hidden Size", yaxis_title="延迟(s)")
fig.write_html("hidden_delay.html")
print("延迟对比图已保存为 hidden_delay.html，浏览器打开查看")