# Small image that serves exported .lkm files with the lkm library.
# Build from the repository root:
#   docker build -f examples/lkm/Dockerfile -t lkm-server .
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LKM_HOME=/cache
# libgomp1: OpenMP runtime used by the llama.cpp binary in --llm managed mode
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml ./
COPY docs/LKM_LIBRARY.md docs/
COPY lkm lkm
COPY logicfoundry logicfoundry
RUN pip install --no-cache-dir ".[serve]" && rm -rf /src
RUN useradd --create-home --uid 10001 lkm && mkdir -p /cache /models && chown lkm /cache /models
USER lkm
WORKDIR /models
EXPOSE 8095
ENTRYPOINT ["lkm"]
CMD ["--help"]
