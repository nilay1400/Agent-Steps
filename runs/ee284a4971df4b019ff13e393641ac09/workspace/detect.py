"""Detect objects with YOLOv8 using local model weights only."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load_model():
    weights = Path("/opt/models/yolov8n.pt")
    # Verify actual read access before invoking YOLO, which otherwise may try
    # downloading weights when a local model is missing.
    try:
        with weights.open("rb") as stream:
            if not stream.read(1):
                raise ValueError(f"Model weights are empty: {weights}")
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot read YOLO weights at {weights}. Grant the runtime user "
            "read access to the file and traversal access to its parent directories."
        ) from exc

    from ultralytics import YOLO

    return YOLO(str(weights))


def detect(image_path):
    """Return dictionaries containing label, confidence and pixel xyxy box.

    Requires ultralytics and readable /opt/models/yolov8n.pt weights.
    Missing or inaccessible input files raise filesystem errors.
    """
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")

    results = _load_model().predict(source=str(image), device="cpu", verbose=False)
    detections = []
    for result in results:
        if result.boxes is None:
            continue
        height, width = result.orig_shape
        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()
        for coordinates, score, class_id in zip(boxes, scores, classes):
            x1, y1, x2, y2 = coordinates
            x1, x2 = (max(0.0, min(float(width), x)) for x in (x1, x2))
            y1, y2 = (max(0.0, min(float(height), y)) for y in (y1, y2))
            if x1 >= x2 or y1 >= y2:
                continue
            detections.append({
                "label": str(result.names[int(class_id)]),
                "confidence": float(score),
                "box": [x1, y1, x2, y2],
            })
    return detections
