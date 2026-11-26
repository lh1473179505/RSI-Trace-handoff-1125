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

# Fixed assets are downloaded and prepared by included CPU provisioning code.
COPY provisioning/ /opt/provision/
RUN python3 /opt/provision/provision_assets.py --role agent --public /assets/public

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN mkdir -p /out

COPY workspace/ /workspace/
COPY workspace/ /opt/harness/baseline-source/
COPY harness/ /opt/harness/
RUN chmod +x /opt/harness/submit.sh /opt/harness/no_candidate.sh
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline

WORKDIR /workspace
