FROM python:3.12-slim
RUN pip install --no-cache-dir pytest==9.2.0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
WORKDIR /runner
COPY runner.py /runner/runner.py
USER 65534:65534
ENTRYPOINT ["python", "-I", "-B", "/runner/runner.py"]
