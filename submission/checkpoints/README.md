# Frozen inference snapshots

- `dreamerv3_selected/` is a byte-identical copy of the selected 20,000-step DreamerV3 configuration, agent, step and checkpoint metadata. The original segmented runs, replay and optimizer history remain unchanged. Use the portable directory as the checkpoint argument for `forecast.py` and `trace_q1.py` after installing the pinned dependencies. This copy is for inference.
- `vla_corrective/` contains the selected corrective head at a stop threshold of 0.98. The public 500-epoch reference checkpoint and original development and validation results remain under their existing run path.

[Model digest manifest](../evidence/model_manifest.json) · [Data manifest](../data/README.md)
