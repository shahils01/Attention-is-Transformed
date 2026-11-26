#!/bin/bash -l
# Workspace setup for the X-VLA -> LU GT-MHA conversion study. Run inside an allocation.
set -euo pipefail
export PYTHONNOUSERSITE=1
B=/scratch/shahils/xvla_lu
cd $B
module load miniforge3/24.3.0-0
echo "[$(date)] LIBERO clone"
[ -d LIBERO ] || git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git
echo "[$(date)] checkpoint"
C=$B/checkpoints/X-VLA-Libero; mkdir -p $C
for f in config.json configuration_florence2.py configuration_xvla.py modeling_florence2.py modeling_xvla.py \
         processing_xvla.py preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json transformer.py action_hub.py README.md model.safetensors; do
  [ -s $C/$f ] || curl -sfL -o $C/$f https://huggingface.co/2toINF/X-VLA-Libero/resolve/main/$f
done
[ -s $C/SHA256_CHECK.txt ] || echo "$(sha256sum $C/model.safetensors | cut -d' ' -f1)  expected 260cc58869125b826e93bcaa60bca3ea37bcc7aaf893d368a991ca14fde9f0c8" > $C/SHA256_CHECK.txt
cat $C/SHA256_CHECK.txt
echo "[$(date)] env xvla"
[ -x $B/envs/xvla/bin/python ] || conda create -y -q -p $B/envs/xvla python=3.10 pip > /dev/null
$B/envs/xvla/bin/pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
$B/envs/xvla/bin/pip install -q -r $B/X-VLA/requirements.txt pytest
echo "[$(date)] env libero"
[ -x $B/envs/libero/bin/python ] || conda create -y -q -p $B/envs/libero python=3.8.13 pip > /dev/null
export PATH=$B/envs/libero/bin:$PATH CMAKE_POLICY_VERSION_MINIMUM=3.5
$B/envs/libero/bin/pip install -q "cmake<3.28"
$B/envs/libero/bin/pip install -q torch==1.13.1 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cpu
$B/envs/libero/bin/pip install -q -r $B/LIBERO/requirements.txt
$B/envs/libero/bin/pip install -q -e $B/LIBERO
$B/envs/libero/bin/pip install -q json_numpy requests "imageio[ffmpeg]" tqdm
echo "[$(date)] repair missing dependencies"
for e in xvla libero; do
  for attempt in 1 2 3 4; do
    missing=$($B/envs/$e/bin/pip check 2>/dev/null | grep "which is not installed" | sed -E 's/.* requires ([^,]+), which is not installed.*/\1/' | sort -u || true)
    [ -z "$missing" ] && break
    echo "$e: installing $(echo $missing | tr '\n' ' ')"
    $B/envs/$e/bin/pip install -q $missing
  done
  echo "$e pip check: $($B/envs/$e/bin/pip check 2>&1 | tail -1)"
done
echo "[$(date)] versions"
$B/envs/xvla/bin/python -c 'import torch, transformers, timm; print("xvla", torch.__version__, transformers.__version__, timm.__version__)'
$B/envs/libero/bin/python -c 'import robosuite, torch, requests, tqdm; print("libero", robosuite.__version__, torch.__version__)'
echo "[$(date)] SETUP DONE"
