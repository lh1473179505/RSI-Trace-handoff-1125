# syntax=docker/dockerfile:1.7
#
# P160_budgeted_compliance_judging -- Harbor-v2 CONTAINER B (the ONE separate verifier).
#
# BUILD CONTEXT is this directory; every COPY below reads from it and nothing
# reaches outside the task directory, so the package is self-contained. The source
# package this was converted from built from the project root, so its COPY lines
# named docker/families/..., template/support/... and tasks/<id>/...; those are
# replaced here by vendored copies inside this context (requirements-family.txt,
# support/, workspace/). No path under the original project, no ../template, no
# original private reference and no run log is referenced at build or run time.
#
# NO BUILD-TIME ASSET DOWNLOAD. The models and the data tiers are EXTERNAL assets,
# mounted read-only under /assets at run time and listed in task.toml
# [metadata.external_assets]. Nothing is baked in, substituted or fetched, and the
# Hugging Face offline switches below keep the default startup path from trying.
#
# STATUS: this Dockerfile has NOT been built. No image, no digest, no pull, no GPU
# run and no asset staging happened while this package was authored. Shipping it is
# not evidence that it builds.
#
# [verifier].environment_mode = "separate", so this is a fresh container that
# inherits nothing from container A except the sanitised source recipe Harbor
# restores at /patch. In this one container, in this order:
#
#   1. diagnose the external /assets mounts and name anything missing;
#   2. re-apply the source-only policy to the received recipe and lay it over a
#      PRISTINE /workspace baked from this package -- never container A's tree;
#   3. RETRAIN from the ORIGINAL fixed start weights under the original 43200 s
#      cap; no exploration checkpoint exists here;
#   4. restore the frozen harness from the trusted copy taken at build time;
#   5. run the ORIGINAL trusted final evaluator on up to 3 artifacts and let
#      it write the reward.
#
# ACCEPTED, DISCLOSED DEVIATION: the source package ran retrain and scoring as two
# separate containers. Here they run sequentially inside this one verifier, because
# the lifecycle is one Explore container and ONE separate verifier. The scoring
# code, the withheld tier, the metric, the artifact limit and the selection rule
# are the original ones; the isolation is weaker and nothing here claims otherwise.

ARG PYTORCH_IMAGE="pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6"
# RSI IMAGE REUSE: source-only stages; no model/data downloads.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6 AS rsi_data_new46_p160_99ccaada
COPY rsi_build_fetch_v2.py rsi-source-new46-P160-99ccaada.json /opt/rsi-download/
RUN python /opt/rsi-download/rsi_build_fetch_v2.py --spec /opt/rsi-download/rsi-source-new46-P160-99ccaada.json --output /payload

FROM image-registry-0003.invalid/namespace_0002/synth_m_qwen_qwen2_5_1_5b_instruct_f767bbbaa2-verifier:sha-44e4123fad366feb AS rsi_asset_15ace1f65ba4b0ec
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    WANDB_MODE=disabled \
    USER=agent \
    LOGNAME=agent \
    HOME=/tmp \
    PYTHONPATH=/opt/harness

# The shared dependency-family profile first and alone, so sibling tasks of the
# same family produce a byte-identical layer. The pins are the existing verified
# shared configuration, copied verbatim; no version was invented or re-resolved.
COPY requirements-family.txt /opt/build/family-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/build/family-requirements.txt \
    && python -m pip check

COPY requirements.txt /opt/build/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/build/task-requirements.txt

COPY workspace/ /workspace/
COPY harness/ /opt/harness/
COPY support/rsi_task_support/ /opt/harness/rsi_task_support/
COPY check_image.py /opt/build/check_image.py
COPY configs/ /opt/configs/

# Harbor requires a dedicated verifier image to provide /tests itself.
COPY [".dockerignore", "/tests/.dockerignore"]
COPY ["Dockerfile", "/tests/Dockerfile"]
COPY ["check_image.py", "/tests/check_image.py"]
COPY ["configs", "/tests/configs"]
COPY ["formal", "/tests/formal"]
COPY ["harness", "/tests/harness"]
COPY ["lib", "/tests/lib"]
COPY ["requirements-family.txt", "/tests/requirements-family.txt"]
COPY ["requirements.txt", "/tests/requirements.txt"]
COPY ["rsi-derived", "/tests/rsi-derived"]
COPY ["rsi-derived-92acde57ce7a.sha256", "/tests/rsi-derived-92acde57ce7a.sha256"]
COPY ["rsi-image-assets.json", "/tests/rsi-image-assets.json"]
COPY ["rsi_verify_image_assets.py", "/tests/rsi_verify_image_assets.py"]
COPY ["support", "/tests/support"]
COPY ["test.sh", "/tests/test.sh"]
COPY ["workspace", "/tests/workspace"]

RUN set -eux; \
    chmod 0755 /workspace/*.sh /opt/harness/*.sh /tests/test.sh /tests/formal/run_formal.sh 2>/dev/null || true; \
    mkdir -p /assets /out /logs/verifier /logs/artifacts /ckpt /patch; \
    chmod -R a+rwX /out /logs /ckpt /patch; \
    chmod -R a+rX,a-w /opt/harness; \
    if [ -d /opt/configs ]; then chmod -R a+rX,a-w /opt/configs; fi; \
    python /opt/build/check_image.py; \
    rm -rf /opt/build; \
    find /opt/harness /workspace /tests -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true; \
    mkdir -p /opt/trusted; \
    cp -a /opt/harness /opt/trusted/harness; \
    cp -a /workspace /opt/pristine-workspace; \
    chmod -R a-w /opt/trusted /opt/pristine-workspace

LABEL org.opencontainers.image.title="P160_budgeted_compliance_judging-verifier" \
      org.rsi.task="P160_budgeted_compliance_judging" \
      org.rsi.family="fam-onpolicy-rollout" \
      org.rsi.phase="verifier-retrain-and-score" \
      org.rsi.assets="external_deferred_see_task_toml_metadata"

WORKDIR /tests

# RSI IMAGE REUSE: only assets declared visible in this container.
COPY --chown=0:0 --chmod=0444 --from=rsi_asset_15ace1f65ba4b0ec /payload/ /assets/models/start/
COPY rsi-image-assets.json rsi_verify_image_assets.py /opt/rsi-image-reuse/
RUN python3 /opt/rsi-image-reuse/rsi_verify_image_assets.py /opt/rsi-image-reuse/rsi-image-assets.json

COPY --chown=0:0 --chmod=0444 ["rsi-derived/92acde57ce7a/", "/assets/data/final/"]
COPY ["rsi-derived-92acde57ce7a.sha256", "/opt/rsi-image-reuse/rsi-derived-92acde57ce7a.sha256"]
RUN sha256sum -c /opt/rsi-image-reuse/rsi-derived-92acde57ce7a.sha256 && find /assets/data/final -type d -exec chmod 0555 {} +
# Keep completed training checkpoints bounded; no model/data bytes are changed.

COPY --from=rsi_data_new46_p160_99ccaada /payload/ /assets/data/train/
COPY --chmod=0444 harness/checkpoint_retention.py /opt/harness/checkpoint_retention.py
RUN python3 -c "import importlib.util; s=importlib.util.spec_from_file_location('rsi_checkpoint_policy','/opt/harness/checkpoint_retention.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); assert (m.POLICY_VERSION,m.PHASE,m.MAX_CHECKPOINTS)==('explore2-retrain3-pins-v3','retrain',3)"
