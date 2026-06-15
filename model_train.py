import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import plotly.graph_objects as go

# ===================== 1. 加载并处理数据（复用前面代码） =====================
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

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

# 转为PyTorch张量
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# 截取部分样本，加快训练速度，不影响模型对比实验
X_train = X_train[:10000]
y_train = y_train[:10000]

# ===================== 2. 定义三个模型：RNN / GRU / LSTM =====================
# 基础时序模型类
class RNN_Model(nn.Module):
    def __init__(self, hidden_size, model_type="RNN"):
        super().__init__()
        self.hidden_size = hidden_size
        self.model_type = model_type
        if model_type == "RNN":
            self.rnn = nn.RNN(input_size=1, hidden_size=hidden_size, batch_first=True)
        elif model_type == "GRU":
            self.rnn = nn.GRU(input_size=1, hidden_size=hidden_size, batch_first=True)
        elif model_type == "LSTM":
            self.rnn = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        # 全连接层，输出预测值
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        if self.model_type == "LSTM":
            out, _ = self.rnn(x)
        else:
            out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

# ===================== 3. 训练函数 + 统计损失、延迟 =====================
def train_and_eval(model, name, hidden_size):
    # 损失函数 + 优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    epochs = 20  # 训练轮数，不用太大
    loss_list = []

    # 开始训练
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train)
        loss = criterion(pred.squeeze(), y_train)
        loss.backward()
        optimizer.step()
        loss_list.append(loss.item())
        print(f"{name} 第{epoch+1}轮 损失值: {loss.item():.6f}")

    # 测试推理延迟（边缘场景要求）
    model.eval()
    start_time = time.time()
    with torch.no_grad():
        _ = model(X_test[:100])  # 推理一批数据
    infer_time = time.time() - start_time

    return loss_list, infer_time

# ===================== 4. 分别训练三个模型 =====================
# 先固定 hidden_size=32 做第一轮对比
hidden_size = 32
print("===== 开始训练 RNN =====")
rnn_model = RNN_Model(hidden_size, "RNN")
rnn_loss, rnn_time = train_and_eval(rnn_model, "RNN", hidden_size)

print("===== 开始训练 GRU =====")
gru_model = RNN_Model(hidden_size, "GRU")
gru_loss, gru_time = train_and_eval(gru_model, "GRU", hidden_size)

print("===== 开始训练 LSTM =====")
lstm_model = RNN_Model(hidden_size, "LSTM")
lstm_loss, lstm_time = train_and_eval(lstm_model, "LSTM", hidden_size)

# ===================== 5. Plotly 绘图：收敛曲线（浏览器打开） =====================
fig = go.Figure()
fig.add_trace(go.Scatter(y=rnn_loss, name="RNN 损失曲线"))
fig.add_trace(go.Scatter(y=gru_loss, name="GRU 损失曲线"))
fig.add_trace(go.Scatter(y=lstm_loss, name="LSTM 损失曲线"))

fig.update_layout(
    title="RNN/GRU/LSTM 训练收敛曲线对比",
    xaxis_title="训练轮数",
    yaxis_title="损失值"
)
# 保存为html文件，双击用浏览器打开
fig.write_html("loss_curve.html")
print("收敛曲线已保存为 loss_curve.html，可浏览器打开查看")
print(f"推理延迟统计：RNN:{rnn_time:.4f}s  GRU:{gru_time:.4f}s  LSTM:{lstm_time:.4f}s")