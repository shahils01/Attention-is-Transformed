#!/bin/bash -l
# One trial per task on one suite, original then converted, same node: separates model vs infrastructure.
set -uo pipefail
W=/scratch/shahils/xvla_lu
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=$W/libero_config PYTHONNOUSERSITE=1
SUITE=${SUITE:-libero_goal}
for VARIANT in original converted; do
  OUT=$W/evals/mini_${VARIANT}_$SUITE/job-$SLURM_JOB_ID; mkdir -p $OUT
  PORT=$((8000 + SLURM_JOB_ID % 900))
  ARGS=(--model_path $W/checkpoints/X-VLA-Libero --port $PORT)
  [ $VARIANT = converted ] && ARGS+=(--converted $W/converted/lu_h4_k100.pt --fast)
  $W/envs/xvla/bin/python -u $W/scripts/serve.py "${ARGS[@]}" > $OUT/server.log 2>&1 &
  S=$!
  for i in $(seq 1 120); do grep -q "Uvicorn running" $OUT/server.log 2>/dev/null && break; sleep 5; done
  START=$(date +%s)
  (cd $W/X-VLA/evaluation/libero && $W/envs/libero/bin/python -u libero_client.py --task_suites $SUITE --server_ip 127.0.0.1 --server_port $PORT --eval_time 1 --output_dir $OUT/$SUITE > $OUT/client.log 2>&1)
  echo "$VARIANT client exit $? after $(( $(date +%s) - START ))s"
  kill -TERM $S; wait $S 2>/dev/null
  f=$(find $OUT/$SUITE -name results.json | head -1); [ -n "$f" ] && grep -o "\"sim/[^\"]*\": [0-9.]*" $f | awk -v v=$VARIANT "{n++; t+=\$NF} END {printf \"MINI %s %d/%d\n\", v, t, n}"
  tr "\r" "\n" < $OUT/client.log | grep -E "it/s\]|s/it\]" | awk "NR%40==0" | tail -3 | cut -c1-160
done
echo MINI DONE
