from pathlib import Path
from detect import detect

IMAGE = str(Path(__file__).parent / "images" / "street.jpg")

def test_detect():
    result = detect(IMAGE)
    assert isinstance(result, list) and result
    for item in result:
        assert isinstance(item["label"], str)
        assert isinstance(item["confidence"], float)
        assert 0 <= item["confidence"] <= 1
        x1, y1, x2, y2 = item["box"]
        assert 0 <= x1 < x2 <= 810
        assert 0 <= y1 < y2 <= 1080
    assert {"bus", "person"} <= {item["label"] for item in result}