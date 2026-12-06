# BERT LU GT-MHA with LU value maps, seed 42, on Palmetto (submitted 2026-12-06)

This is a second submission of the DeltaAI job (anayak2 3727478, still queued, estimated start 2026-12-07 14:24). It was added because DeltaAI's queue was slow. Whichever job starts first runs, and the other is cancelled. DeltaAI is cancelled only after the Palmetto job has passed its preflight and begun training.

- **Code.** The snapshot 9b72635 (`bert_lu_value_maps_seed42_20261205/source`) is copied with its git history and checked clean at start. The trainer puts the snapshot's `src` first on `sys.path`.
- **Inputs.** WikiText-103 raw, the smoke data and the four bert-base-uncased config and tokenizer files were copied from DeltaAI. The sha256 values are unchanged, and `inputs-staged.sha256` is rewritten to Palmetto paths and checked at every start.
- **Environment.** `build_venv.slurm` (CPU job 22167477, 23 min) built `/scratch/shahils/bert_lu_value_maps_palmetto_20261206/venv` from `requirements.txt`, the exact versions of the DeltaAI venv `lgma-clean`. `venv-freeze-palmetto.txt` lists the same 78 packages at the same versions, plus `wheel`, which DeltaAI also has. Key versions: Python 3.12.13 (3.12.9 on DeltaAI), torch 2.12.0+cu130, transformers 4.57.3, datasets 3.1.0, accelerate 1.14.0 and triton 3.7.0. `pip check` passes. pytest 9.1.1 sits in a separate directory for the preflight.
- **Training (`train.slurm`, job 22167502, afterok 22167477).** The flags and global batch (4 × 32 × 2) are the same as on DeltaAI, run on 4 H100 or H200 with nodeai07 excluded. The job first runs the DeltaAI preflight in the same allocation: the tests, a four-rank two-step run, and a resume. The GPU-name check accepts H100/H200 instead of GH200. Training starts only once the preflight passes. Wall-time handoff and requeue work as on DeltaAI, with a 3-day limit and `--time-min` of 4 hours. The one addition is for an attempt preempted before its first checkpoint: it is moved to `aborted_attempts/` and restarted from the same seed.
- **Comparison caveat.** The comparison run, plain LU seed 42, used 4 GH200 (aarch64). This run would use H100/H200 (x86_64) with the same package versions.

## Jobs

- 22167502 started 2026-12-06 16:29 on nodeai02 (4 H100) and failed within a second, before anything ran. The four bert-base-uncased files in the HF cache are symlinks into `blobs/`, and only the symlinks had been copied. The blobs were then copied and all four hashes checked OK.
- 22169518: resubmitted unchanged. DeltaAI 3727478 is still queued; whichever starts first runs, as above.
