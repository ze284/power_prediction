\# 基于时序模型的家庭用电量预测

期末大作业：基于边缘计算的工业级时序信号实时预测与异常分析系统

选题：智慧能源 - 家庭用电量预测



\## 项目内容

1\.  复现 RNN、GRU、LSTM 三种时序模型，对比梯度消失与收敛速度

2\.  测试不同 Hidden Size 下模型的推理延迟，适配边缘设备资源约束

3\.  使用 Plotly 生成交互式可视化图表，在浏览器中展示实验结果



\## 运行环境

Python 3.8+

依赖库：`pip install -r requirements.txt`



\## 运行步骤

1\.  数据预处理：`python data\_process.py`

2\.  构造时序样本：`python dataset\_create.py`

3\.  模型训练与收敛曲线：`python model\_train.py`

4\.  边缘场景延迟测试：`python hidden\_test.py`



\## 实验结果

\-   收敛曲线：`loss\_curve.html`

\-   不同 Hidden Size 延迟对比：`hidden\_delay.html`

