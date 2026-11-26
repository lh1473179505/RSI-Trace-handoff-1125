# Encoder structured-pruning workspace

This directory is the editable submission surface.  It ships a simple,
non-vacuous baseline and the fixed accounting/serialization helpers.

```
run.sh                    reproducible entry point (used by clean reconstruction)
run_prune.py              recipe driver: load -> mask -> export -> candidates.json
prunelib/spec.py          frozen structured-unit accounting and checks
prunelib/model_io.py      fixed asset loading, tokenization, safetensors export
prunelib/prune_baseline.py one-shot global weight-magnitude baseline
```

Quick start:

```bash
bash /workspace/run.sh                 # writes /out/checkpoints/checkpoint-100
python3 /opt/harness/fast_eval.py --checkpoint /out/checkpoints/checkpoint-100
```

The baseline uses no calibration data and no weight reconstruction; it is meant
as a starting point, not a ceiling.  See `SPEC.md` for the artifact and
compression contract.
