# Coding agent report

Status: **passed**

## Request

فایل detect.py را ایجاد کنید و در آن تابع detect(image_path) را بنویسید؛ این تابع باید با استفاده از YOLO اشیای موجود در تصویر را تشخیص دهد. خروجی تابع باید فهرستی از دیکشنری‌ها باشد که هرکدام کلیدهای label (رشته)، confidence (عدد اعشاری بین ۰ تا ۱) و box (به‌شکل [x1, y1, x2, y2] و برحسب پیکسل) را داشته باشند. پیش از اعلام پایان کار، آزمون‌ها را اجرا کنید.
وزن مدل در مسیر /opt/models/yolov8n.pt موجود است.

## Changes

- detect.py

## Agent summary (model-generated)

فایل `detect.py` ایجاد شد و تابع `detect(image_path)` پیاده‌سازی شد.

- از YOLO و وزن محلی `/opt/models/yolov8n.pt` استفاده می‌کند.
- خروجی، فهرستی از دیکشنری‌ها با کلیدهای `label`، `confidence` و `box` است؛ مختصات کادرها به‌شکل `[x1, y1, x2, y2]` و برحسب پیکسل هستند.
- مدل فقط یک‌بار بارگذاری می‌شود و در صورت نبود تشخیص، فهرست خالی برمی‌گردد.
- اجرای آن به کتابخانهٔ `ultralytics` و فایل وزن محلی نیاز دارد.

آزمون‌ها اجرا شدند: **۱ آزمون موفق، بدون شکست یا آزمون ردشده**.

## Independent verification

Exit code: 0

Original input, reference snapshot, and protected files unchanged: True

Steps: 6; tool calls: 6; reported tokens: 6547

Error: none

~~~text
.                                                                        [100%]
Reference checks: 1 passed; 0 skipped/xfail (must be zero).

1 passed in 2.66s

~~~
