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

# Pinned public assets are downloaded and preprocessed during the build.
COPY provision.py /opt/provision/provision.py
RUN python3 /opt/provision/provision.py --role agent --public /assets/public --dev /assets/dev --work /tmp/provision

# Editable starter source plus the trusted source-patch harness.
COPY workspace/ /workspace/
COPY workspace/ /opt/harness/baseline-source/
COPY harness/ /opt/harness/
RUN chmod +x /opt/harness/submit.sh /opt/harness/no_candidate.sh
RUN python3 /opt/harness/patch_submission.py init --source /opt/harness/baseline-source --policy /opt/harness/submission-policy.json --destination /opt/harness/baseline

RUN chmod +x /workspace/run.sh /opt/harness/fast_eval.py \
 && chmod -R a-w /assets/public /assets/dev

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /workspace
CMD ["bash"]
