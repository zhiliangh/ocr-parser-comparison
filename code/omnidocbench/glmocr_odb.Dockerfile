# GLM-OCR image for the v1 ODB run (eval/prompts/v1-odb-glmocr.md, OD10): the frozen trial's
# step4/code/glmocr.Dockerfile, with one addition: pip is constrained to the frozen container package list
# (step4/code/glmocr_container_packages.txt without its two "@ file://" lines), so that a rebuild after the
# trial resolves the SDK's selfhosted extra to the same versions. Nothing else differs.
# Build context: tmp/glmocr/build/ (glmocr-src.tar sha256 d5f8dda5..., glmocr_worker.py, glmocr_config.vendor.yaml,
# frozen-constraints.txt).
FROM vllm/vllm-openai:v0.19.0-ubuntu2404@sha256:69234fc31ff1d5e1687b2f06bba39e0f8c58dd4755f0508dbe0595cd3692b851

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY glmocr-src.tar /opt/glmocr-src.tar
COPY frozen-constraints.txt /opt/nomi-frozen-constraints.txt
RUN mkdir -p /opt/nomi && tar -xf /opt/glmocr-src.tar -C /opt && \
    python3 -m pip freeze --all > /opt/nomi/pip-freeze-before.txt && \
    python3 -m pip freeze --all | grep -iE '^(torch|torchvision|torchaudio|triton|vllm)==' > /opt/nomi/constraints.txt && \
    python3 -m pip install --break-system-packages -c /opt/nomi/constraints.txt -c /opt/nomi-frozen-constraints.txt "/opt/glmocr-src[selfhosted]" \
        > /opt/nomi/pip-install.log 2>&1 || (tail -50 /opt/nomi/pip-install.log; exit 1) && \
    python3 -m pip freeze --all > /opt/nomi/pip-freeze-after.txt && \
    (diff /opt/nomi/pip-freeze-before.txt /opt/nomi/pip-freeze-after.txt > /opt/nomi/pip-freeze.diff || true)

COPY glmocr_config.vendor.yaml /opt/nomi/glmocr_config.vendor.yaml
COPY glmocr_worker.py /opt/nomi/glmocr_worker.py

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

WORKDIR /opt/nomi
ENTRYPOINT ["python3", "-B", "/opt/nomi/glmocr_worker.py"]
