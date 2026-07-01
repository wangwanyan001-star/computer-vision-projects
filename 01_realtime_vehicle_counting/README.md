# Real-time Vehicle Counting via Live Traffic CCTV

基于 YOLOv3 的实时交通摄像头车辆计数系统，结合 MQTT 协议将检测结果发布至数字孪生平台。

## 项目背景

接入新南威尔士州 Live Traffic CCTV API（187路摄像头，每15秒更新一帧），
对指定摄像头进行实时车辆分类计数并推送至 MQTT broker，在数字孪生系统中可视化。

## 系统架构

```
NSW Live Traffic API
        ↓ 每15秒拉取图像
YOLOv3 目标检测（cvlib）
        ↓ 按类别计数（car/truck/bus/bicycle/motorcycle/train）
MQTT Publisher（paho-mqtt，TLS加密）
        ↓
数字孪生平台（idigitaltwin.org）实时可视化
        ↓
CSV 日志持久化
```

## 技术实现

- **YOLOv3**（COCO预训练）检测6类车辆目标，置信度阈值 0.25
- **paho-mqtt** 通过 TLS 加密发布 JSON 格式消息
- 每15秒轮询一次，最长运行30分钟，累计采集约120条记录/摄像头
- AEST 时间戳（UTC+10）与摄像头刷新频率同步

## 环境配置

```bash
pip install cvlib opencv-python paho-mqtt requests pandas numpy matplotlib
```

## 使用方法

```bash
# 设置 MQTT 连接信息（环境变量）
export MQTT_HOST=your.mqtt.broker
export MQTT_USERNAME=your_username
export MQTT_PASSWORD=your_password
export MQTT_TLS_CERT=path/to/cert.pem
export MQTT_TOPIC=your/topic

python vehicle_counting.py
```

结果自动保存为 `vehicle_count_<cam_id>.csv`。

## 技术栈

- **cvlib / YOLOv3** — 实时目标检测
- **OpenCV** — 图像读取与处理
- **paho-mqtt** — MQTT 消息发布（TLS）
- **requests / pandas / numpy** — 数据获取与处理
