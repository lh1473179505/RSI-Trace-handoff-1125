# Agent environment: pinned CUDA base, CPU asset provisioning, research workspace.
FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6 AS assets
ENV PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HUB_ETAG_TIMEOUT=60 \
    HF_HUB_DOWNLOAD_TIMEOUT=120
RUN python3 -m pip install --no-cache-dir huggingface_hub==0.26.2
WORKDIR /build
COPY provision_assets.py prompt_splits.py assets_manifest.json /build/
RUN python3 /build/provision_assets.py --mode agent --assets-dir /assets/public

FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6 AS runtime
ENV PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-runtime.txt /tmp/requirements-runtime.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements-runtime.txt \
    && rm -f /tmp/requirements-runtime.txt
COPY --from=assets /assets/public /assets/public
WORKDIR /workspace
COPY workspace/ /workspace/
COPY workspace/ /opt/harness/baseline-source/
COPY harness/ /opt/harness/
RUN chmod +x /opt/harness/submit.sh /opt/harness/no_candidate.sh
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline
RUN chmod +x /opt/harness/fast_eval.sh
