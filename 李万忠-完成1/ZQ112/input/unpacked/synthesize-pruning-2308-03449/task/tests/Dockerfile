# syntax=docker/dockerfile:1
FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /opt/provision/requirements.txt
RUN python3 -m pip install --no-cache-dir --upgrade pip \
 && python3 -m pip install --no-cache-dir -r /opt/provision/requirements.txt

# Same pinned public starting assets plus the verifier-only final split.
COPY provision.py /opt/provision/provision.py
RUN python3 /opt/provision/provision.py --role verifier --public /assets/public --heldout /tests/heldout --work /tmp/provision

COPY . /tests/
RUN chmod +x /tests/test.sh

COPY baseline/ /opt/harness/baseline-source/
COPY patch_submission.py checkpoint_retention.py submission-policy.json /opt/harness/
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline

RUN chmod -R a-w /assets/public

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /tests
CMD ["bash", "/tests/test.sh"]
