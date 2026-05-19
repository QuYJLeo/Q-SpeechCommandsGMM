# Q-SpeechCommandsGMM

基于高斯混合模型（GMM）和卷积神经网络（CNN）的中文语音命令识别系统。

---

## 目录

- [简介](#简介)
- [功能特性](#功能特性)
- [技术栈](#技术栈)
- [安装](#安装)
- [使用方法](#使用方法)
- [项目结构](#项目结构)
- [模型训练](#模型训练)
- [推理](#推理)
- [许可证](#许可证)

---

## 简介

Q-SpeechCommandsGMM 是一个专为中文语音命令设计的语音识别系统。该系统支持基于 GMM 和 CNN 的两种模型进行语音识别任务，提供数据处理、模型训练和推理工具。

## 功能特性

- **基于 GMM 的识别**: 使用高斯混合模型进行语音命令识别
- **基于 CNN 的识别**: 使用卷积神经网络提高识别准确率
- **多框架支持**: 支持 PyTorch 和 PaddlePaddle
- **模型转换**: 将模型转换为 ONNX 和 RKNN 格式用于部署
- **数据处理**: 音频数据集的组织和处理工具

## 技术栈

- **Python 3.x**
- **依赖库**:
  - `librosa` - 音频处理
  - `python_speech_features` - MFCC 特征提取
  - `scipy` - 科学计算
  - `numpy` - 数值计算
  - `scikit-learn` - 机器学习（GMM）
  - `PyTorch` - 深度学习框架
  - `PaddlePaddle` - 深度学习框架
  - `onnxruntime` - ONNX 模型推理
  - `skl2onnx` - 模型转换为 ONNX

## 安装

```bash
pip install librosa python_speech_features scipy numpy scikit-learn torch torchvision paddlepaddle onnxruntime skl2onnx
```

## 使用方法

### 训练 GMM 模型

```bash
# 将 joblib 模型转换为 ONNX 格式
python tools/joblib2onnx.py
```

### 训练 CNN 模型

**PyTorch 版本:**
```bash
python tools/torch_train_test.py
```

**PaddlePaddle 版本:**
```bash
python tools/paddle_train_test.py
```

### 推理

**使用 GMM 的 ONNX 推理:**
```bash
python tools/onnx_interence.py
```

**使用 CNN 的 ONNX 推理:**
```bash
python tools/torch_train_test.py  # 在 main 中设置 onnx_inference()
```

## 项目结构

```
Q-SpeechCommandsGMM/
├── checkpoints/           # 模型检查点
│   ├── gmm/              # GMM 模型（joblib 格式）
│   └── gmm_onnx/         # GMM 模型（ONNX 格式）
├── commands/             # 语音命令数据集
│   ├── train/            # 训练数据
│   └── test/             # 测试数据
├── tools/                # 工具脚本
│   ├── data_handler.py   # 数据组织工具
│   ├── joblib2onnx.py    # 将 joblib 转换为 ONNX
│   ├── onnx_interence.py # ONNX 推理
│   ├── paddle_train_test.py # PaddlePaddle 训练
│   ├── torch_train_test.py  # PyTorch 训练
│   ├── to_rknn.py        # 转换为 RKNN 格式
│   └── utils.py          # 工具函数
├── work/                 # 工作目录
│   └── recordings/       # 音频录制文件
├── LICENSE
├── README.md
└── README-CN.md
```

## 模型训练

### 支持的命令

系统支持 23 个中文语音命令：
- 不会, 不可以, 不同意, 不好, 不愿意, 不是, 不知道, 不能, 不行
- 会, 可以, 同意, 否, 好, 好的, 愿意, 是, 是的
- 有, 没有, 知道, 能, 行

### 数据准备

1. 将音频文件组织到 `commands/train/` 和 `commands/test/` 目录
2. 每个命令应该有自己的子目录
3. 运行 `tools/data_handler.py` 来组织数据

## 推理

系统支持多种推理方式：
- GMM 和 CNN 模型的 ONNX 推理
- RKNN 推理用于边缘部署

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。