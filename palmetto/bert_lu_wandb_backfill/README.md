# BERT LU GT-MHA: W&B backfill

The BERT LU pretraining cohort on DeltaAI (`deltaai/train_bert_mlm_lu_anayak2_gh200x4.slurm`, seeds 42–44) was launched with `--report-to none`, so it logs nothing to W&B. Each checkpoint's `trainer_state.json` holds the full history, and these files upload it without touching the training job.

- `mirror_and_upload.sh`: run from the workstation. Copies the run metadata and the newest complete checkpoint's `trainer_state.json` from DeltaAI to `/scratch/shahils/bert_lu_wandb_backfill/runs` on Palmetto, then submits `upload.slurm`.
- `upload.slurm`: CPU-only Palmetto job that runs `bert_lu_wandb_backfill.py --once`.
- `bert_lu_wandb_backfill.py`: logs the rows not yet uploaded to project `bert-gt-mha` (entity `i2rLAB`) as run `bert_base_lu_wikitext103_seed{seed}_v1`, with the metric names of the Hugging Face W&B callback. The count of uploaded rows is kept in `state/` on Palmetto, so repeated runs append.

The upload runs on Palmetto because DeltaAI rejects jobs without a GPU and a one-GPU job did not start there. The runs are tagged `backfilled-from-trainer-state` and carry no system metrics.
