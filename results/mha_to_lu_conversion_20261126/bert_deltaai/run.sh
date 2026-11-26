#!/bin/bash
set -euo pipefail
module load python/miniforge3_pytorch/2.12.0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/work/hdd/biad/sshaik4/lgma_jobs/mha_to_lu_conversion_20261126/code/src
cd /work/hdd/biad/sshaik4/lgma_jobs/mha_to_lu_conversion_20261126
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -W ignore -m pytest -q -p no:cacheprovider code/tests/test_mha_conversion.py
python -W ignore -u measure_bert_gpu.py --checkpoint /work/hdd/biad/sshaik4/lgma_jobs/mha_to_lu_conversion_20261126/bert_mha_seed44 --inputs /work/hdd/biad/sshaik4/lgma_jobs/bert_full_mlm_inputs_20261104 --out /work/hdd/biad/sshaik4/lgma_jobs/mha_to_lu_conversion_20261126/bert_conversion_c4.json --groups 4 --heal-steps 300
