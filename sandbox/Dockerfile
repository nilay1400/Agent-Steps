FROM python:3.12-slim
RUN apt-get -o Acquire::Retries=10 update && apt-get -o Acquire::Retries=10 install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --default-timeout=100 --retries 10 torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --default-timeout=100 --retries 10 pytest==9.2.0 ultralytics==8.4.233 && pip uninstall -y opencv-python && pip install --no-cache-dir --default-timeout=100 --retries 10 opencv-python-headless==4.13.0.92
ADD --chmod=644 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt /opt/models/yolov8n.pt
RUN chmod 755 /opt/models
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 YOLO_CONFIG_DIR=/tmp YOLO_AUTOINSTALL=false MPLCONFIGDIR=/tmp OMP_NUM_THREADS=1
WORKDIR /runner
COPY runner.py /runner/runner.py
USER 65534:65534
ENTRYPOINT ["python", "-I", "-B", "/runner/runner.py"]