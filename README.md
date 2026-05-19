# Q-SpeechCommandsGMM

A speech command recognition system using Gaussian Mixture Models (GMM) and Convolutional Neural Networks (CNN) for Chinese speech commands.

---

## Table of Contents

- [Introduction](#introduction)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Training](#model-training)
- [Inference](#inference)
- [License](#license)

---

## Introduction

Q-SpeechCommandsGMM is a speech command recognition system designed for Chinese speech commands. The system supports both GMM-based and CNN-based models for speech recognition tasks. It provides tools for data processing, model training, and inference.

## Features

- **GMM-based Recognition**: Gaussian Mixture Models for speech command recognition
- **CNN-based Recognition**: Convolutional Neural Networks for improved accuracy
- **Multi-framework Support**: Support for PyTorch and PaddlePaddle
- **Model Conversion**: Convert models to ONNX and RKNN formats for deployment
- **Data Handling**: Tools for organizing and processing audio datasets

## Tech Stack

- **Python 3.x**
- **Libraries**:
  - `librosa` - Audio processing
  - `python_speech_features` - MFCC feature extraction
  - `scipy` - Scientific computing
  - `numpy` - Numerical computing
  - `scikit-learn` - Machine learning (GMM)
  - `PyTorch` - Deep learning framework
  - `PaddlePaddle` - Deep learning framework
  - `onnxruntime` - ONNX model inference
  - `skl2onnx` - Model conversion to ONNX

## Installation

```bash
pip install librosa python_speech_features scipy numpy scikit-learn torch torchvision paddlepaddle onnxruntime skl2onnx
```

## Usage

### Training GMM Models

```bash
# Convert joblib models to ONNX format
python tools/joblib2onnx.py
```

### Training CNN Models

**PyTorch version:**
```bash
python tools/torch_train_test.py
```

**PaddlePaddle version:**
```bash
python tools/paddle_train_test.py
```

### Inference

**ONNX Inference with GMM:**
```bash
python tools/onnx_interence.py
```

**ONNX Inference with CNN:**
```bash
python tools/torch_train_test.py  # Set onnx_inference() in main
```

## Project Structure

```
Q-SpeechCommandsGMM/
├── checkpoints/           # Model checkpoints
│   ├── gmm/              # GMM models (joblib format)
│   └── gmm_onnx/         # GMM models (ONNX format)
├── commands/             # Speech command datasets
│   ├── train/            # Training data
│   └── test/             # Test data
├── tools/                # Utility scripts
│   ├── data_handler.py   # Data organization tools
│   ├── joblib2onnx.py    # Convert joblib to ONNX
│   ├── onnx_interence.py # ONNX inference
│   ├── paddle_train_test.py # PaddlePaddle training
│   ├── torch_train_test.py  # PyTorch training
│   ├── to_rknn.py        # Convert to RKNN format
│   └── utils.py          # Utility functions
├── work/                 # Working directory
│   └── recordings/       # Audio recordings
├── LICENSE
├── README.md
└── README-CN.md
```

## Model Training

### Supported Commands

The system supports 23 Chinese speech commands:
- 不会, 不可以, 不同意, 不好, 不愿意, 不是, 不知道, 不能, 不行
- 会, 可以, 同意, 否, 好, 好的, 愿意, 是, 是的
- 有, 没有, 知道, 能, 行

### Data Preparation

1. Organize audio files into `commands/train/` and `commands/test/` directories
2. Each command should have its own subdirectory
3. Run `tools/data_handler.py` to organize data

## Inference

The system supports multiple inference methods:
- ONNX inference for both GMM and CNN models
- RKNN inference for edge deployment

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**中文文档**: [README-CN.md](README-CN.md)