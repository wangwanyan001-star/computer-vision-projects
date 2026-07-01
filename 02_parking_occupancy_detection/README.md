# Parking Occupancy Detection with YOLOv8

基于 YOLOv8 的停车场占用检测系统，在 PKLot 数据集上微调分类模型，
对 Barry Street 真实停车场场景进行占用状态识别，验证准确率 **99.8%**。

## 项目背景

原始实现基于 MATLAB ResNet50 微调（准确率 97.64%）；
本项目用 YOLOv8n-cls 复现相同任务，在相同数据集上取得更高精度，同时大幅降低推理延迟。

参考论文：Acharya & Khoshelham (2020), "Real-time image-based parking occupancy detection using deep learning"
GitHub: https://github.com/DebadityaRMIT/Parking

## 数据集

| 数据集 | 说明 | 数量 |
|--------|------|------|
| PKLotSegmentedSampled | 单车位裁剪图（Empty/Occupied） | 3000 张 |
| BarryStreetData | Barry Street 完整停车场场景 | 100 张 |

## 方法

```
PKLotSegmentedSampled（3000张）
    ↓ 8:2 分割 → train / val
YOLOv8n-cls 微调（10 epochs，imgsz=64，batch=32，CPU）
    ↓ ~5分钟训练
Barry Street 推理（单车位分类）
    ↓
占用率统计 + 结果可视化
```

## 结果对比

| 方法 | 模型 | 验证准确率 | 推理速度 |
|------|------|-----------|----------|
| 原始 MATLAB | ResNet50 微调 | 97.64% | — |
| 本项目（Python） | YOLOv8n-cls | **99.8%** | ~1 ms/图（CPU） |

## 环境配置

```bash
pip install ultralytics
```

## 使用方法

```bash
# 完整流程（数据准备 + 训练 + 推理）
python parking_detection.py

# 分步运行
python parking_detection.py --prepare   # 准备 train/val 数据集
python parking_detection.py --train     # 训练模型
python parking_detection.py --predict   # Barry Street 推理
```

## 项目结构

```
02_parking_occupancy_detection/
├── parking_detection.py     # 主脚本（数据准备 / 训练 / 推理）
├── PKLotSegmentedSampled/   # 原始数据（未上传）
├── BarryStreetData/         # 测试数据（未上传）
├── dataset/                 # 生成的 train/val 分割（未上传）
└── runs/                    # 训练输出（模型权重、指标图）
```

## 技术栈

- **YOLOv8n-cls**（Ultralytics）— 图像分类微调
- **Python 3.10**
