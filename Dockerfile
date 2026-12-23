# syntax=docker/dockerfile:1.7
# One image, several roles. The command picks the role:
#   api      uvicorn fitscan.api.main:app on 8000 (default)
#   worker   celery -A fitscan.tasks worker
#   beat     celery -A fitscan.tasks beat
#   migrate  alembic upgrade head
# See docker-compose.prod.yml for the production wiring. fitscan is internal
# only: never publish its port or give it a public domain.

FROM python:3.11-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app \
    PYTHONPATH=/app
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential git curl tini libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1001 -s /bin/bash app \
    && mkdir -p /data /app/data/models && chown -R app:app /data /app
# chumpy's setup.py imports numpy and pip, so both go in before it, outside
# build isolation. torch comes from the CPU index: the servers have no GPU.
RUN pip install --upgrade pip setuptools wheel \
    && pip install numpy==1.26.4 \
    && pip install --no-build-isolation chumpy==0.70 \
    && pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt /tmp/requirements-docker.txt
# HOME is /home/app for root too, so the pip runs above leave root-owned dirs
# there; numba (rembg's matting) then has nowhere to write its cache.
RUN pip install -r /tmp/requirements-docker.txt && chown -R app:app /home/app
USER app
# Bake the rembg u2net weights so a cold container never downloads them mid-scan.
RUN python -c "from rembg import new_session; new_session('u2net')"
WORKDIR /app
EXPOSE 8000
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uvicorn", "fitscan.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Local development: the source tree is bind-mounted over /app.
FROM base AS dev
USER root
RUN pip install "pytest>=7.4.0" "pytest-asyncio>=0.21.0" "pytest-cov>=4.1.0" "freezegun>=1.5.0" \
      "ruff>=0.1.0" "black>=23.0.0" "mypy>=1.6.0" \
    && chown -R app:app /home/app
USER app

FROM base AS production
COPY --chown=app:app . /app
RUN pip install --user --no-deps -e .
