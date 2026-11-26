FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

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

# Verifier-only provisioning: public train/dev plus the hidden final split.
COPY provision_assets.py prepare_dataset.py /opt/provision/
RUN CUDA_VISIBLE_DEVICES= python3 /opt/provision/provision_assets.py \
        --mode verifier --dest /assets --heldout /tests/heldout --work /tmp/provision \
    && rm -rf /tmp/provision

COPY . /tests/
COPY baseline/ /opt/harness/baseline-source/
COPY patch_submission.py checkpoint_retention.py submission-policy.json /opt/harness/
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline
RUN chmod +x /tests/test.sh

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf-home \
    CUDA_VISIBLE_DEVICES=0
WORKDIR /tests
