#!/bin/bash -l
#SBATCH --job-name=lu-value-maps-tests
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/shahils/lu_value_maps_20261205/tests-%j.log
# CPU tests of LU value maps: branch, both TinyStories protocol lineages, and the BERT snapshot.
set -uo pipefail
D=/scratch/shahils/lu_value_maps_20261205
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
export TMPDIR=$D/tmp; mkdir -p $TMPDIR
XVLA=/scratch/shahils/xvla_lu/envs/xvla/bin/python
FLOWM=/home/shahils/.conda/envs/flowm/bin/python
# pytest for the TinyStories training environment (Python 3.12), linked from the 3.10 environment.
X=$(ls -d /scratch/shahils/xvla_lu/envs/xvla/lib/python3.10/site-packages)
P=$D/pytest-312-$SLURM_JOB_ID; mkdir -p $P
for m in pytest _pytest pluggy iniconfig pygments py.py; do ln -s $X/$m $P/$m; done
status=0
run() { local name=$1 py=$2 dir=$3; shift 3
  echo "===== $name ($($py -c 'import sys, torch; print(sys.version.split()[0], torch.__version__)'))"
  (cd $D/$dir && PYTHONPATH=$D/$dir/src:${EXTRA:-} $py -m pytest -c /dev/null -q -p no:cacheprovider \
      --basetemp $TMPDIR/$name -rfE "$@" 2>&1 | tail -25) ; local s=${PIPESTATUS[0]}
  echo "== $name exit $s"; [[ $s == 0 ]] || status=1; }
run branch $XVLA branch tests/test_lu_value_maps.py tests/test_fixed_base_lu.py tests/test_lu_export.py \
    tests/test_diagnostics_accounting.py tests/test_lgma_attention.py tests/test_kv_cache.py
EXTRA=$P run ts_deltaai $FLOWM ts_deltaai tests/test_tinystories_lu_values_protocol.py tests/test_lu_value_maps.py \
    tests/test_fixed_base_lu.py tests/test_tinystories_protocol_contract.py tests/test_tinystories_protocol_training.py
EXTRA=$P run ts_palmetto $FLOWM ts_palmetto tests/test_tinystories_lu_values_protocol.py tests/test_lu_value_maps.py \
    tests/test_fixed_base_lu.py tests/test_tinystories_protocol_contract.py tests/test_tinystories_protocol_training.py
run bert $XVLA bert tests/test_lu_value_maps.py tests/test_fixed_base_lu.py tests/test_lgma_attention.py \
    tests/test_bert_integration.py -k "fixed_base_lu or lu_value or not bert"
echo "ALL_DONE status=$status"
