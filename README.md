# Computer Vision Projects

实时目标检测与图像分类项目合集。

## 项目列表

### 01 · Real-time Vehicle Counting
[→ 详情](01_realtime_vehicle_counting/README.md)

基于 YOLOv3 的实时交通摄像头车辆计数系统。接入 NSW Live Traffic CCTV API，
每15秒检测并分类车辆（car/truck/bus/bicycle/motorcycle/train），通过 MQTT 推送至数字孪生平台实时可视化。

**技术栈：** YOLOv3 · OpenCV · paho-mqtt · requests · pandas

---

### 02 · Parking Occupancy Detection
[→ 详情](02_parking_occupancy_detection/README.md)

基于 YOLOv8 的停车场占用状态检测。在 PKLot 数据集（3000张单车位图像）上微调 YOLOv8n-cls，
验证准确率 **99.8%**，超越原始 MATLAB ResNet50 基准（97.64%）。

**技术栈：** YOLOv8 · Ultralytics · Python 3.10
