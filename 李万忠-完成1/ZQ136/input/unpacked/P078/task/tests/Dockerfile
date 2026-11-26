# Harbor-v2 verifier image (container B: RETRAIN then SCORE) for P078_automaton_constrained_control.
#
# Same base image, same dependency set, same harness and the same pristine
# baseline workspace as container A, built from this directory as its own
# context:
#
#   docker build -f tests/Dockerfile tests/
#
# A Docker build context cannot reach outside its own directory, which is why
# the harness, the support package, the baseline workspace and the requirements
# appear here as well as under environment/: same bytes, two contexts.
#
# B additionally bakes a read-only trusted copy of the harness at
# /opt/rsi-trusted/harness, taken before any candidate code can exist, and the
# formal scripts under /tests. tests/test.sh applies the exported
# candidate.patch to the pristine /workspace, runs the ORIGINAL retrain entry
# point from the original fixed inputs, restores and re-verifies the harness,
# and only then invokes the task's own final evaluator.
#
# NOT BUILT, and nothing here downloads an asset.

ARG PYTORCH_IMAGE="pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6"
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    WANDB_MODE=disabled \
    USER=agent \
    LOGNAME=agent \
    HOME=/tmp \
    PYTHONPATH=/opt/harness

# The shared family layer first and alone, so every task in the family produces
# a byte-identical layer here and the builder reuses it.
COPY requirements/family-fam-sft-preference.txt /opt/build/family-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/build/family-requirements.txt \
    && python -m pip check

# No task layer of its own: environment/requirements.txt adds nothing, because
# this task imports only the standard library. The file is copied so that a
# future addition changes one place and the build log shows it was considered.
COPY requirements.txt /opt/build/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/build/task-requirements.txt

COPY workspace/ /workspace/
COPY configs/ /workspace/configs/
COPY harness/ /opt/harness/
COPY support/rsi_task_support/ /opt/harness/rsi_task_support/
COPY support/vendor/ /opt/harness/vendor/
# The original copied the whole shared asset_manifests directory, but this
# task passes no manifest_key to rsi_task_support.assets: its asset check is
# a presence and shape check, as its own harness comments state. Copying 79
# sibling manifests would only expose their filenames, so the line is dropped.
COPY check_image.py /opt/build/check_image.py

ARG RSI_AGENT_UID=20003
ARG RSI_AGENT_GID=20003

RUN chmod 0755 /workspace/run.sh /opt/harness/*.sh \
    && mkdir -p /assets /out /logs \
    && chmod -R a+rwX /workspace /out \
    && chown -R "${RSI_AGENT_UID}:${RSI_AGENT_GID}" /workspace \
    && chmod -R a+rX,a-w /opt/harness \
    && python /opt/build/check_image.py \
    && rm -rf /opt/build \
    && { find /opt/harness /workspace -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true; }

LABEL org.opencontainers.image.title="P078_automaton_constrained_control" \
      org.rsi.task="P078_automaton_constrained_control" \
      org.rsi.family="fam-sft-preference" \
      org.rsi.official_ai4ai="false" \
      org.rsi.model_start="none: the learner starts from nothing" \
      org.rsi.data_source="configuration tiers generated host-side by environment/build_env_assets.py and pinned by digest in harness/derived_pins.json"

WORKDIR /workspace
CMD ["bash"]

# ---------------------------------------------------------------------------
# Harbor-v2 packaging additions (container B)
# ---------------------------------------------------------------------------
# The trusted copy is taken HERE, at build time, before any candidate code
# exists, and made unwritable. tests/lib/restore_harness.py hashes the live
# /opt/harness against it, repairs it before training, and verifies it again
# immediately before scoring. Detection and repair inside one container is
# weaker than the original's separate scoring container; task.toml says so.
RUN set -eux; \
    mkdir -p /opt/rsi-trusted; \
    cp -a /opt/harness /opt/rsi-trusted/harness; \
    { find /opt/rsi-trusted -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true; }; \
    chmod -R a-w /opt/rsi-trusted
COPY . /tests
RUN set -eux; \
    chmod 0755 /tests/test.sh /tests/run_formal.sh; \
    mkdir -p /logs/artifacts /logs/verifier /out /ckpt; \
    chmod -R a+rwX /logs /out /ckpt; \
    { find /tests -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true; }
WORKDIR /tests

# Existing derived tier, role-isolated and checksum verified.
COPY ["rsi-derived/99ccaada8dad/", "/assets/data/train/"]
COPY ["rsi-derived-99ccaada8dad.sha256", "/opt/rsi-image-reuse/rsi-derived-99ccaada8dad.sha256"]
RUN sha256sum -c /opt/rsi-image-reuse/rsi-derived-99ccaada8dad.sha256 && chmod -R a+rX,a-w /assets/data/train

# Existing derived tier, role-isolated and checksum verified.
COPY ["rsi-derived/92acde57ce7a/", "/assets/data/final/"]
COPY ["rsi-derived-92acde57ce7a.sha256", "/opt/rsi-image-reuse/rsi-derived-92acde57ce7a.sha256"]
RUN sha256sum -c /opt/rsi-image-reuse/rsi-derived-92acde57ce7a.sha256 && chmod -R a+rX,a-w /assets/data/final

# Enforce phase visibility in this single verifier container.
COPY train-isolated.sh training-boundary.json /opt/rsi-image-reuse/
RUN bash /opt/rsi-image-reuse/train-isolated.sh --check-only
# Keep completed training checkpoints bounded; no model/data bytes are changed.
COPY --chmod=0444 harness/checkpoint_retention.py /opt/harness/checkpoint_retention.py
# Immutable role-specific checkpoint retention policy.
RUN python3 -c "import importlib.util; s=importlib.util.spec_from_file_location('rsi_checkpoint_policy','/opt/harness/checkpoint_retention.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert (m.POLICY_VERSION,m.PHASE,m.MAX_CHECKPOINTS)==('explore2-retrain3-pins-v3','retrain',3)"
