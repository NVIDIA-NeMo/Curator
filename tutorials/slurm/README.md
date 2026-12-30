# Slurm Tutorials

This directory contains examples for running NeMo Curator on Slurm clusters, including single jobs and job arrays.

## Checkpoint and writer output modes

The sample `array_pipeline.py` uses the default `mode="ignore"` for its text writers. This is safe with the sample's default `CHECKPOINT_PATH=${OUTPUT_DIR}` setting.

If you adapt the sample to use a writer with `mode="overwrite"`, keep `CHECKPOINT_PATH` outside that writer's output directory. Overwrite recursively removes its output directory and can delete the Slurm `run.json` configuration and completion metadata if the checkpoint is nested there. Use separate sibling directories, for example `/shared/output/my-jsonl-dataset` and `/shared/checkpoints/my-jsonl-run`.

Do not use `mode="overwrite"` when resuming a run from existing checkpoint state. Completed source partitions may be skipped, so deleted output rows will not necessarily be written again. Use `mode="ignore"` when resuming. To start a new logical run, use both a fresh checkpoint path and a fresh output path.
