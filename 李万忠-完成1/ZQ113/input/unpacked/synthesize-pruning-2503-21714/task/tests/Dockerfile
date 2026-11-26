FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir \
        transformers==4.46.3 \
        tokenizers==0.20.3 \
        safetensors==0.4.5 \
        huggingface_hub==0.26.2 \
        pyarrow==18.1.0 \
        numpy==1.26.4

# Fixed starting/training assets for reconstruction and the verifier-only tier.
COPY provisioning/ /opt/provision/
RUN python3 /opt/provision/provision_assets.py --role verifier --public /assets/public --heldout /tests/heldout

COPY . /tests/
RUN chmod +x /tests/test.sh

COPY baseline/ /opt/harness/baseline-source/
COPY patch_submission.py checkpoint_retention.py submission-policy.json /opt/harness/
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /workspace
