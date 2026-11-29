"""Fungsi pemuatan model dan pemrosesan gambar untuk penghitung kendaraan."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

# Kelas kendaraan COCO yang ingin dihitung. Nama mengikuti label model Ultralytics.
VEHICLE_CLASSES = ["bicycle", "motorcycle", "car", "bus", "truck"]
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}


def load_model(model_path: str = None) -> YOLO:
    """
    Memuat bobot YOLO lokal.

    MODEL_PATH dapat diatur ke file bobot sendiri, misalnya /app/models/best.pt.
    Jika tidak diatur, Ultralytics memakai bobot yolov8n.pt dan mengunduhnya
    satu kali ke cache lokal ketika belum tersedia.
    """
    selected_path = model_path or os.getenv("MODEL_PATH", "yolov8n.pt")
    path = Path(selected_path)

    if path.suffix.lower() == ".pt" and path.exists():
        return YOLO(str(path))

    # Nama bobot resmi Ultralytics, misalnya yolov8n.pt, dikenali oleh YOLO.
    # Pada penggunaan pertama, bobot akan disimpan di cache lokal Ultralytics.
    return YOLO(selected_path)


def detect_vehicles(
    model: YOLO,
    image: Image.Image,
    confidence: float = 0.35,
    image_size: int = 640,
) -> Tuple[Image.Image, List[Dict]]:
    """
    Menjalankan inferensi dan menggambar kotak pembatas pada salinan gambar.

    YOLO melakukan letterbox/resize, normalisasi tensor, inferensi, dan
    non-maximum suppression (NMS) melalui pipeline Ultralytics.
    """
    rgb_image = image.convert("RGB")
    results = model.predict(
        source=np.asarray(rgb_image),
        conf=float(confidence),
        imgsz=int(image_size),
        classes=sorted(VEHICLE_CLASS_IDS),
        verbose=False,
    )

    detections: List[Dict] = []
    result = results[0]

    if result.boxes is not None:
        names = result.names
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = names[class_id]
            score = float(box.conf.item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": score,
                "box": [x1, y1, x2, y2],
            })

    # Gambar hasil pada salinan gambar asli agar gambar sumber tidak berubah.
    annotated = rgb_image.copy()
    draw = ImageDraw.Draw(annotated)

    for item in detections:
        x1, y1, x2, y2 = item["box"]
        label = f'{item["class_name"]} {item["confidence"]:.2f}'
        draw.rectangle((x1, y1, x2, y2), outline="lime", width=3)

        # Latar label meningkatkan keterbacaan di atas foto yang ramai.
        text_box = draw.textbbox((x1, max(0, y1 - 18)), label)
        draw.rectangle(text_box, fill="lime")
        draw.text((x1, max(0, y1 - 18)), label, fill="black")

    return annotated, detections


def summarize_detections(detections: List[Dict]) -> Dict[str, int]:
    """Mengembalikan jumlah setiap kelas, termasuk kelas yang bernilai nol."""
    counts = {name: 0 for name in VEHICLE_CLASSES}
    for item in detections:
        name = item["class_name"]
        if name in counts:
            counts[name] += 1
    return counts
