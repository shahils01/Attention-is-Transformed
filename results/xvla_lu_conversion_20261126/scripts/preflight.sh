#!/bin/bash -l
set -euo pipefail
W=/scratch/shahils/xvla_lu
export PYTHONNOUSERSITE=1 LIBERO_CONFIG_PATH=$W/libero_config
cd $W/X-VLA
$W/envs/xvla/bin/python -c "import sys; sys.path[:0]=[\"$W/X-VLA\", \"$W/lgma/src\"]; import torch, transformers, timm, json_numpy, fastapi, uvicorn; from models.modeling_xvla import XVLA; from models.processing_xvla import XVLAProcessor; import lgma.xvla_conversion; print(\"xvla env ok\", torch.__version__, transformers.__version__)"
cd $W/X-VLA/evaluation/libero
$W/envs/libero/bin/python -c "import json_numpy, requests, imageio, robosuite; from libero.libero import benchmark, get_libero_path; print(\"libero env ok\", robosuite.__version__, get_libero_path(\"bddl_files\"))"
