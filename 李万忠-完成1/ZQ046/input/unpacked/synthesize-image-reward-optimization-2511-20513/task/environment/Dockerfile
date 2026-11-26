FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# The patch publisher/replayer uses git; no GPU is used during the build.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip==24.3.1 \
    && python3 -m pip install --no-cache-dir \
        transformers==4.46.3 \
        tokenizers==0.20.3 \
        huggingface_hub==0.26.2 \
        safetensors==0.4.5 \
        pillow==11.1.0 \
        numpy==2.2.6

# CPU-only provisioning from pinned public identities. This step verifies
# sha256/size, extracts the archive, creates the global prompt split, converts
# the trusted base checkpoint to safetensors, and enforces the 20/10 GB limits.
COPY provision_assets.py prepare_dataset.py /opt/provision/
RUN CUDA_VISIBLE_DEVICES= python3 /opt/provision/provision_assets.py \
        --mode agent --dest /assets --work /tmp/provision \
    && rm -rf /tmp/provision

COPY workspace/ /workspace/
COPY workspace/ /opt/harness/baseline-source/
COPY harness/ /opt/harness/
RUN chmod +x /opt/harness/submit.sh /opt/harness/no_candidate.sh
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf-home \
    CUDA_VISIBLE_DEVICES=0
WORKDIR /workspace
