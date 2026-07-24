# 语言聊天模型项目

一个用于学习大语言模型（LLM）和知识蒸馏原理的简单实现项目。

## 目录结构

```
language/
├── src/                    # 源代码目录
│   ├── __init__.py
│   ├── utils.py            # 工具类：位置编码、掩码、Tokenizer
│   ├── transformer.py      # Transformer核心架构
│   ├── chat_model.py       # 聊天模型（基于Transformer）
│   └── distillation.py     # 知识蒸馏模型
├── examples/               # 示例脚本
│   ├── simple_chat.py      # 简单聊天示例
│   ├── train_chat_model.py # 训练聊天模型示例
│   └── distillation_example.py # 知识蒸馏示例
├── docs/                   # 文档目录
│   └── 原理介绍.md          # 原理详解文档
├── requirements.txt        # 依赖配置
├── setup.py                # 项目安装配置
└── .gitignore              # Git忽略配置
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- NumPy
- tqdm

## 快速开始

### 1. 激活虚拟环境

项目已配置虚拟环境，激活方式如下：

**Windows PowerShell：**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt：**

```cmd
.\.venv\Scripts\activate.bat
```

**Linux/Mac：**

```bash
source .venv/bin/activate
```

激活成功后，终端提示符会显示 `(.venv)` 前缀。

### 2. 安装依赖

如果虚拟环境中缺少依赖，运行以下命令安装：

```bash
pip install -r requirements.txt
```

### 3. 运行示例

#### 简单聊天测试

```bash
python examples/simple_chat.py
```

输出示例：

```
=== 创建聊天模型 ===
模型参数数量: 1,889,892

=== 测试模型生成 ===
输入: hello world
输出: word_67 word_98 word_35 ...

=== 测试Tokenizer ===
原始文本: hello world this is a test
编码后: tensor([1, 3, 3, 3, 3, 3, 3, 2])
解码后: <UNK> <UNK> <UNK> <UNK> <UNK> <UNK>
```

#### 训练聊天模型

```bash
python examples/train_chat_model.py
```

输出示例：

```
=== 初始化 ===
模型参数数量: 1,909,142

=== 开始训练 ===
Epoch 1/10 - Loss: 0.9396
Epoch 2/10 - Loss: 0.4823
...
Epoch 10/10 - Loss: 0.4713

=== 训练完成 ===
```

#### 知识蒸馏示例

```bash
python examples/distillation_example.py
```

输出示例：

```
=== 初始化 ===
Teacher模型参数数量: 11,174,550
Student模型参数数量: 262,422

=== 第一步: 预训练Teacher模型 ===
Teacher Epoch 1/10 - Loss: 1.0448
...

=== 第二步: 知识蒸馏训练Student模型 ===
Distillation Epoch 1/10 - Loss: 10.7857
...

=== 模型大小对比 ===
Teacher模型: 11,174,550 参数
Student模型: 262,422 参数
压缩比例: 2.35%
```

## 核心模块说明

### 1. Transformer架构

文件：[src/transformer.py](src/transformer.py)

实现了完整的Transformer架构，包括：

- MultiHeadAttention：多头自注意力机制
- EncoderLayer：编码器单层
- DecoderLayer：解码器单层
- Transformer：整体架构

### 2. 聊天模型

文件：[src/chat_model.py](src/chat_model.py)

基于Transformer的聊天模型，支持：

- 文本生成（自回归方式）
- Top-K采样和Temperature控制
- 训练和推理

### 3. 知识蒸馏

文件：[src/distillation.py](src/distillation.py)

实现了知识蒸馏功能：

- DistillationLoss：蒸馏损失函数（软损失+硬损失）
- DistillationTrainer：Teacher-Student蒸馏训练器
- SelfDistillationTrainer：自蒸馏训练器

### 4. 工具类

文件：[src/utils.py](src/utils.py)

提供辅助功能：

- PositionalEncoding：位置编码
- create_masks：创建掩码
- Tokenizer：简单的分词器

## 原理文档

详细的原理说明请参考：[docs/原理介绍.md](docs/原理介绍.md)

文档内容包括：

- 大语言模型（LLM）基础原理
- Transformer架构详解
- 自注意力机制原理
- 知识蒸馏原理
- 代码实现解析

## 使用指南

### 虚拟环境管理

**创建虚拟环境：**

```bash
python -m venv .venv
```

**激活虚拟环境：**

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Command Prompt
.\.venv\Scripts\activate.bat

# Linux/Mac
source .venv/bin/activate
```

**退出虚拟环境：**

```bash
deactivate
```

**安装依赖：**

```bash
pip install -r requirements.txt
```

**导出依赖：**

```bash
pip freeze > requirements.txt
```

### 模型训练

1. 修改训练数据或参数
2. 运行训练脚本：

```bash
python examples/train_chat_model.py
```

### 知识蒸馏

1. 先训练Teacher模型
2. 使用Teacher模型蒸馏训练Student模型
3. 运行蒸馏脚本：

```bash
python examples/distillation_example.py
```

## 参数说明

| 参数         | 默认值 | 说明            |
| ------------ | ------ | --------------- |
| vocab_size   | 100    | 词汇表大小      |
| num_layers   | 4      | Transformer层数 |
| d_model      | 128    | 模型维度        |
| num_heads    | 4      | 注意力头数      |
| dff          | 512    | 前馈网络维度    |
| dropout_rate | 0.1    | Dropout率       |
| alpha        | 0.5    | 蒸馏软损失权重  |
| temperature  | 2.0    | 蒸馏温度系数    |

## 常见问题

### Q1: 生成结果为什么是 `<UNK>`？

A: 当前Tokenizer使用简化的词汇表，测试输入的词不在词汇表中会被标记为`<UNK>`。实际使用时需要使用真实的Tokenizer和更大的词汇表。

### Q2: 如何修改模型参数？

A: 在创建模型时传入参数：

```python
model = ChatModel(
    vocab_size=200,
    num_layers=6,
    d_model=256,
    num_heads=8
)
```

### Q3: 如何使用真实数据训练？

A: 修改示例脚本中的 `create_sample_data` 函数，替换为真实的对话数据集。

### Q4: 虚拟环境激活失败？

A: 在Windows PowerShell中可能需要执行：

```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

然后重新打开终端。

## 扩展阅读

- 论文：《Attention is All You Need》
- 论文：《Distilling the Knowledge in a Neural Network》
- PyTorch官方Transformer教程
- HuggingFace Transformers文档

## 许可证

MIT License
