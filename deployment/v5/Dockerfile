FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app
COPY src/geopolicy_v5/selector.py src/geopolicy_v5/serve.py /app/geopolicy_v5/
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=2s --start-period=5s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz',timeout=1).close()"]
ENTRYPOINT ["python", "-m", "geopolicy_v5.serve", "--host", "0.0.0.0"]
CMD ["--checkpoint", "/model/selector.json"]
