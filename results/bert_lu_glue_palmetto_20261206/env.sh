# Sourced by every GLUE job: venv with the DeltaAI lgma-clean versions, offline HF caches copied from
# DeltaAI (GLUE parquet snapshot and the evaluate glue metric module), code = LU cohort source 8786bfa.
G=/scratch/shahils/bert_lu_glue_palmetto_20261206
source /scratch/shahils/bert_lu_value_maps_palmetto_20261206/venv/bin/activate
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HOME="$G/hf" HF_HUB_CACHE="$G/hf/hub" HF_DATASETS_CACHE="$G/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 WANDB_MODE=disabled
cd "$G/code"
# The repository borrows git objects from DeltaAI, so the code is checked by file hash against the
# DeltaAI copy of revision 8786bfa instead of by git.
sha256sum --quiet -c "$G/code_launch/code_sha256.txt"
export PYTHONPATH="$G/code/src"
