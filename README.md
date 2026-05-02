# 基于图神经网络的英语作文评级

这是一个用于“自动英语作文评分”的图神经网络项目骨架。项目将每篇作文转换成词共现图：节点表示单词，边表示固定窗口内的共现关系；然后使用 GCN 对整篇作文进行图级回归，预测作文分数。

## 项目结构

```text
.
├── configs/default.yaml              # 训练配置
├── data/sample_essays.csv            # 可直接试跑的小样例数据
├── src/gnn_essay_grader/
│   ├── config.py                     # 配置加载
│   ├── dataset.py                    # CSV 数据集与图样本构建
│   ├── text_graph.py                 # 文本清洗、词表、图构建
│   ├── model.py                      # GCN 回归模型
│   ├── train.py                      # 训练入口
│   ├── evaluate.py                   # 评估入口
│   └── predict.py                    # 单篇/批量预测入口
└── tests/test_text_graph.py          # 图构建单元测试
```

## 环境安装

建议使用 Python 3.10 或以上版本。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

PyTorch Geometric 的安装可能因 CUDA / CPU 环境不同而不同。如果 `pip install -r requirements.txt` 无法安装 `torch-geometric`，请按官方说明选择与你本机 PyTorch 版本匹配的安装命令。

## 数据格式

训练数据使用 CSV，至少包含两列：

| 字段 | 说明 |
| --- | --- |
| `essay` | 英语作文文本 |
| `score` | 人工评分，数值型 |

示例见 [data/sample_essays.csv](data/sample_essays.csv)。

## 训练

```bash
python -m gnn_essay_grader.train --config configs/default.yaml
```

训练完成后，模型会保存到 `checkpoints/best_model.pt`。

## 评估

```bash
python -m gnn_essay_grader.evaluate --config configs/default.yaml --checkpoint checkpoints/best_model.pt
```

## 预测

预测单篇作文：

```bash
python -m gnn_essay_grader.predict --config configs/default.yaml --checkpoint checkpoints/best_model.pt --text "My favorite subject is English because it helps me communicate with the world."
```

预测 CSV 文件：

```bash
python -m gnn_essay_grader.predict --config configs/default.yaml --checkpoint checkpoints/best_model.pt --input data/sample_essays.csv --output outputs/predictions.csv
```

## 后续可扩展方向

- 使用预训练词向量或 Transformer embedding 初始化节点特征。
- 引入依存句法图、句子层图或段落层图，而不仅是词共现图。
- 将回归任务改为等级分类，或同时输出分数与诊断反馈。
- 加入 ASAP / TOEFL11 等真实公开数据集的预处理脚本。
