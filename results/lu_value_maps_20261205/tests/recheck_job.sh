#!/bin/bash -l
#SBATCH --job-name=lu-value-maps-recheck
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/shahils/lu_value_maps_20261205/recheck-%j.log
# The three older protocol tests that failed, on the new lineages and on the unchanged v2 source.
set -uo pipefail
D=/scratch/shahils/lu_value_maps_20261205
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TMPDIR=$D/tmp
FLOWM=/home/shahils/.conda/envs/flowm/bin/python
X=/scratch/shahils/xvla_lu/envs/xvla/lib/python3.10/site-packages
P=$D/pytest-312-$SLURM_JOB_ID; mkdir -p $P
for m in pytest _pytest pluggy iniconfig pygments py.py; do ln -s $X/$m $P/$m; done
V2=$D/ts_palmetto_v2; rm -rf $V2; git -C /scratch/shahils/lu-training-sources/tinystories-lu-palmetto-v2-h500k archive HEAD | (mkdir -p $V2 && tar xf - -C $V2)
TESTS="tests/test_tinystories_protocol_contract.py::test_exposure_is_derived_from_effective_batch_and_schedule tests/test_tinystories_protocol_training.py::test_locked_resume_checks_lineage_and_replays_dropout_and_sampler"
for dir in ts_palmetto_v2 ts_palmetto ts_deltaai; do
  echo "===== $dir"
  (cd $D/$dir && PYTHONPATH=$D/$dir/src:$P $FLOWM -m pytest -c /dev/null -q -p no:cacheprovider --basetemp $TMPDIR/re-$dir \
      -x --tb=short $TESTS 2>&1 | grep -v "^  warn\|Warning" | tail -40)
done
echo RECHECK_DONE
