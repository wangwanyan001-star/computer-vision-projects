"""
Real-time Vehicle Counting via Live Traffic CCTV
=================================================
Uses YOLOv3 to detect and count vehicles from live NSW traffic camera images,
then publishes results to an MQTT broker for digital twin integration.

Pipeline:
  CCTV API → fetch image → YOLOv3 detection → count by category → MQTT publish → CSV log

Dependencies:
    pip install cvlib opencv-python paho-mqtt requests pandas numpy
"""

import json
import time
from datetime import datetime, timedelta

import cv2
import cvlib as cv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import requests
from cvlib.object_detection import draw_bbox

# ── MQTT Configuration (set via environment variables or replace with your own) ──
import os

MQTT_HOST     = os.getenv("MQTT_HOST", "your.mqtt.broker.host")
MQTT_PORT     = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME", "your_username")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "your_password")
MQTT_TLS_CERT = os.getenv("MQTT_TLS_CERT", "path/to/cert.pem")
MQTT_TOPIC    = os.getenv("MQTT_TOPIC", "your/topic")

# ── CCTV Configuration ────────────────────────────────────────────────────────
# NSW Live Traffic camera API endpoint
CCTV_API = "https://api.example.com/cams?cam_ids="

# Camera IDs to monitor (replace with your assigned camera IDs)
CCTV_IDS = ["CAM_ID_1", "CAM_ID_2"]

# Vehicle categories supported by YOLOv3 COCO classes
VEHICLE_CATEGORIES = ["bicycle", "motorcycle", "bus", "car", "truck", "train"]

# Polling interval matches camera refresh rate (seconds)
POLL_INTERVAL = 15

# Total monitoring duration
MAX_DURATION = 30 * 60  # 30 minutes


# ── MQTT Callbacks ────────────────────────────────────────────────────────────

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        print(f"MQTT connection failed: {reason_code}")
    else:
        print(f"MQTT connected: {reason_code}")
        client.subscribe(MQTT_TOPIC)


def on_publish(client, userdata, mid, reason_code, properties):
    print("Message published to MQTT broker")


# ── Image Fetching ────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    )
}


def fetch_image(url: str) -> np.ndarray:
    """Download a CCTV image from URL and decode to numpy array (BGR)."""
    response = requests.get(url, headers=HEADERS, timeout=10)
    img_array = np.asarray(bytearray(response.content), dtype="uint8")
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)


# ── Vehicle Detection ─────────────────────────────────────────────────────────

def detect_vehicles(image: np.ndarray, confidence: float = 0.25) -> dict:
    """
    Run YOLOv3 detection on a single image.
    Returns a dict of {category: count} for all vehicle categories.
    """
    _, labels, _ = cv.detect_common_objects(image, confidence=confidence, model="yolov3")
    return {cat: labels.count(cat) for cat in VEHICLE_CATEGORIES}


def visualise_detections(image: np.ndarray, save_path: str = None):
    """Draw bounding boxes on image and optionally save to file."""
    bbox, labels, conf = cv.detect_common_objects(image, confidence=0.25, model="yolov3")
    output = draw_bbox(image, bbox, labels, conf)
    rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 6))
    plt.imshow(rgb)
    plt.axis("off")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()


# ── MQTT Payload Builder ──────────────────────────────────────────────────────

def build_payload(device_id: str, timestamp: str, counts: dict) -> str:
    """Serialize vehicle counts into a JSON string for MQTT publishing."""
    return json.dumps({
        "deviceID":   device_id,
        "timeStamp":  timestamp,
        "car":        counts.get("car", 0),
        "truck":      counts.get("truck", 0),
        "bus":        counts.get("bus", 0),
        "bicycle":    counts.get("bicycle", 0),
        "motorcycle": counts.get("motorcycle", 0),
        "train":      counts.get("train", 0),
    })


def aest_timestamp() -> str:
    """Return current time in Australian Eastern Standard Time (UTC+10)."""
    return (datetime.utcnow() + timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


# ── Main Loop ─────────────────────────────────────────────────────────────────

def main():
    # Connect to MQTT broker
    mqttc = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    mqttc.on_connect = on_connect
    mqttc.on_publish = on_publish
    mqttc.username_pw_set(MQTT_USERNAME, password=MQTT_PASSWORD)
    mqttc.tls_set(MQTT_TLS_CERT)
    mqttc.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    mqttc.loop_start()

    # Query camera metadata
    url = CCTV_API + ",".join(CCTV_IDS)
    camera_info = requests.get(url).json()["data"]
    print(f"Monitoring {len(camera_info)} cameras: {[c['title'] for c in camera_info]}")

    # Per-camera data logs
    records = {cam["id"]: [] for cam in camera_info}

    start = time.time()
    while time.time() - start < MAX_DURATION:
        ts = aest_timestamp()

        for cam in camera_info:
            image = fetch_image(cam["image"])
            counts = detect_vehicles(image)

            # Log locally
            records[cam["id"]].append({"timeStamp": ts, **counts})

            # Publish to MQTT
            payload = build_payload(f"vehicle_count_{cam['id']}", ts, counts)
            print(payload)
            msg = mqttc.publish(MQTT_TOPIC, payload)
            msg.wait_for_publish()

        time.sleep(POLL_INTERVAL)

    # Save results to CSV
    for cam_id, rows in records.items():
        df = pd.DataFrame(rows)
        path = f"vehicle_count_{cam_id}.csv"
        df.to_csv(path, index=False)
        print(f"Saved {path}  ({len(df)} records)")


if __name__ == "__main__":
    main()
