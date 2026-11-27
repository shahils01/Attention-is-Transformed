#!/bin/bash -l
# LIBERO evaluation of one X-VLA variant on one GPU node.
# Usage: [FAST=1] [SUITES="libero_10 ..."] eval_screen.sh NAME TRIALS_PER_TASK [CONVERTED_PT] [RECORD_DIR]
set -euo pipefail
NAME=$1; TRIALS=$2; CONVERTED=${3:-}; RECORD=${4:-}
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
W=/scratch/shahils/xvla_lu
NODE=$(hostname -s)
if grep -qx "$NODE" $W/config/bad_render_nodes.txt 2>/dev/null; then
  echo "refusing to screen on $NODE: LIBERO EGL rendering is pathologically slow there"; exit 3
fi
OUT=$W/evals/$NAME/job-${SLURM_JOB_ID:-local}
mkdir -p $OUT
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=$W/libero_config PYTHONNOUSERSITE=1
PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
echo "node $NODE gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) port $PORT fast=${FAST:-0}" | tee $OUT/info.txt
ARGS=(--model_path $W/checkpoints/X-VLA-Libero --port $PORT)
[ -n "$CONVERTED" ] && ARGS+=(--converted $CONVERTED)
[ -n "$RECORD" ] && ARGS+=(--record_dir $RECORD)
[ "${FAST:-0}" = "1" ] && ARGS+=(--fast)
$W/envs/xvla/bin/python -u $W/scripts/serve.py "${ARGS[@]}" > $OUT/server.log 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  grep -q "Uvicorn running" $OUT/server.log && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -30 $OUT/server.log; exit 1; }
  sleep 5
done
cd $W/X-VLA/evaluation/libero
PIDS=()
for SUITE in $SUITES; do
  $W/envs/libero/bin/python -u libero_client.py --task_suites $SUITE --server_ip 127.0.0.1 \
    --server_port $PORT --eval_time $TRIALS --output_dir $OUT/$SUITE > $OUT/client_$SUITE.log 2>&1 &
  PIDS+=($!)
done
STATUS=0
for pid in "${PIDS[@]}"; do wait $pid || STATUS=1; done
kill -TERM $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true
for SUITE in $SUITES; do
  f=$(find $OUT/$SUITE -name results.json 2>/dev/null | head -1)
  [ -n "$f" ] && grep -o '"sim/[^"]*": [0-9.]*' $f | awk -v s=$SUITE '{n++; t+=$NF} END {printf "RESULT %s %d/%d\n", s, t, n}'
done
exit $STATUS
