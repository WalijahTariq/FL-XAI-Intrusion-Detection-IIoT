# Training pipeline (optional): reproduces the paper and writes the website
# files artifacts/results.json and artifacts/detector.json.
# The image holds only Python and the packages; docker compose mounts the
# project folder at /project, so it always runs your current code and data.
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /project
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

CMD ["python", "scripts/run_pipeline.py", "--min-accuracy", "0.90"]
