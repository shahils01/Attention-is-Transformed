#!/bin/bash
#SBATCH --job-name=bert-luv-venv
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/shahils/bert_lu_value_maps_palmetto_20261206/logs/%x-%j.log
# CPU-only: build the BERT LU value-map venv with the DeltaAI package versions, plus pytest in its own dir.
set -euo pipefail
B=/scratch/shahils/bert_lu_value_maps_palmetto_20261206
export PIP_CACHE_DIR=/scratch/shahils/.cache/pip PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
test ! -e "$B/venv"
/home/shahils/.conda/envs/flowm/bin/python3.12 -m venv "$B/venv"
"$B/venv/bin/python" -m pip install --quiet pip==26.2.1 wheel==0.48.0
"$B/venv/bin/python" -m pip install --quiet -r "$B/code/requirements.txt"
"$B/venv/bin/python" -m pip install --quiet --target "$B/pytest-packages" pytest==9.1.1
"$B/venv/bin/python" -m pip check
"$B/venv/bin/python" -m pip freeze > "$B/logs/venv-freeze.txt"
"$B/venv/bin/python" - <<'PY'
import sys, torch, transformers, datasets, accelerate, triton
print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__,
      "datasets", datasets.__version__, "accelerate", accelerate.__version__, "triton", triton.__version__)
PY
echo VENV_BUILT
