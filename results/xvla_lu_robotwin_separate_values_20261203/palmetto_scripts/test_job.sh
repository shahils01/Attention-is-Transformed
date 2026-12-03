#!/bin/bash -l
#SBATCH --job-name=xvla-sepval-tests
#SBATCH --account=cuuser_yue6_imitation_learning_shahil
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/shahils/xvla_lu/sepval_20261203/tests-%j.log
# CPU tests of the separate-value-group conversion against a staged copy of the X-VLA lgma tree.
set -euo pipefail
W=/scratch/shahils/xvla_lu; T=$W/sepval_20261203
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
rm -rf "$T/lgma_test" && cp -r "$W/lgma" "$T/lgma_test"
cp "$T/stage/src/lgma/mha_conversion.py" "$T/stage/src/lgma/xvla_conversion.py" "$T/lgma_test/src/lgma/"
cp "$T/stage/tests/test_xvla_conversion.py" "$T/lgma_test/tests/"
cd "$T/lgma_test"
PYTHONPATH="$T/lgma_test/src:$T/lgma_test/tests" $W/envs/xvla/bin/python -m pytest -q -p no:cacheprovider \
    tests/test_xvla_conversion.py tests/test_mha_conversion.py tests/test_fixed_base_lu.py -rfE 2>&1 | tail -30
echo TESTS_DONE
