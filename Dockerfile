# The scan2cad web app. Python 3.12, because rapidocr-onnxruntime has no builds for newer versions.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY scan2cad ./scan2cad
COPY docs ./docs
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
# Saved drawings. A new volume mounted here gets the owner of this folder.
RUN mkdir /data && chown 1000:1000 /data
ENV SCAN2CAD_DATA=/data
USER 1000:1000
# One worker only: open drawings and their undo steps live in this process's memory.
CMD ["uvicorn", "scan2cad.cad.web.app:app", "--host", "0.0.0.0", "--port", "8765"]
