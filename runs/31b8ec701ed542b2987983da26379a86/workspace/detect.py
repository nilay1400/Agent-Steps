"""Object detection using the locally supplied YOLOv8 weights."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load_model():
    """Load the local model once, without downloading weights."""
    from ultralytics import YOLO

    weights = Path('/opt/models/yolov8n.pt')
    if not weights.is_file():
        raise FileNotFoundError(f'YOLO weights not found: {weights}')
    return YOLO(str(weights))


def detect(image_path):
    """Return labels, confidence scores and pixel XYXY boxes for an image.

    Requires ultralytics and the local /opt/models/yolov8n.pt weights.
    An image with no detections returns an empty list.
    """
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f'Image not found: {image}')

    results = _load_model().predict(source=str(image), device='cpu', verbose=False)
    detections = []
    for result in results:
        if result.boxes is None:
            continue
        height, width = result.orig_shape
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, x2 = (max(0.0, min(float(width), float(x))) for x in (x1, x2))
            y1, y2 = (max(0.0, min(float(height), float(y))) for y in (y1, y2))
            if x1 >= x2 or y1 >= y2:
                continue
            detections.append({
                'label': str(result.names[int(box.cls.item())]),
                'confidence': float(box.conf.item()),
                'box': [x1, y1, x2, y2],
            })
    return detections
