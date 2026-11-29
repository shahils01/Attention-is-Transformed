#!/bin/bash -l
# RoboTwin 2.0 evaluation of X-VLA on one GPU node (server + parallel clients). Run inside an allocation.
# Copy of rt2_eval.sh with the evaluation seed taken from EVAL_SEED (default 0). Seed s uses scenes from 2000*(1+s).
# Usage: eval_robotwin.sh NAME TASK_CONFIG EPISODES NSHARDS [TASK ...]   (no tasks = all 50)
#   TASK_CONFIG: demo_clean (leaderboard Easy) | demo_randomized (Hard)
# Env: MODEL (default X-VLA-RoboTwin2 checkpoint), SERVE_ARGS (extra serve.py args, e.g. --record_dir DIR)
set -euo pipefail
NAME=$1; CFG=$2; EPISODES=$3; NSHARDS=$4; shift 4
R=/scratch/shahils/vla_research; X=/scratch/shahils/xvla_lu
MODEL=${MODEL:-$R/checkpoints/X-VLA-RoboTwin2}
if [ $# -gt 0 ]; then TASKS=("$@"); else
  mapfile -t TASKS < <(sed -n '/^ALL_TASKS = \[/,/^\]/p' $R/scripts/robotwin_client.py | grep -o '"[a-z0-9_]*"' | tr -d '"'); fi
OUT=$X/robotwin_evals/$NAME/job-${SLURM_JOB_ID:-local}; mkdir -p $OUT
# A free port chosen by the OS: a fixed jobid-based port can collide with other servers on a shared node.
PORT=$(/scratch/shahils/xvla_lu/envs/xvla/bin/python -c "import socket; s=socket.socket(); s.bind((\"127.0.0.1\", 0)); print(s.getsockname()[1])")
# Each RoboTwin client (SAPIEN + CuRobo) takes up to ~7.5 GB on randomized scenes and the server ~4 GB.
# Over-subscribing the GPU makes CUDA OOM inside rollouts, which the client silently drops as episodes.
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MAX_SHARDS=$(( (GPU_MB - 4500) / 7500 )); [ $MAX_SHARDS -ge 1 ] || MAX_SHARDS=1
if [ $NSHARDS -gt $MAX_SHARDS ]; then echo "capping shards $NSHARDS -> $MAX_SHARDS for ${GPU_MB} MiB GPU"; NSHARDS=$MAX_SHARDS; fi
echo "node $(hostname -s) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) port $PORT cfg $CFG seed ${EVAL_SEED:-0} episodes $EPISODES tasks ${#TASKS[@]} shards $NSHARDS" | tee $OUT/info.txt
source /scratch/shahils/vla_research/scripts/scratch_env.sh
# CuRobo was built with GCC 12: load its libstdc++ (GLIBCXX_3.4.29) for the RoboTwin clients
module load $(module -t avail gcc 2>&1 | grep -E "^gcc/12\." | sort -V | tail -1)
export LD_LIBRARY_PATH=$(dirname $(g++ -print-file-name=libstdc++.so.6)):${LD_LIBRARY_PATH:-}
$X/envs/xvla/bin/python -u $X/scripts/serve.py --model_path $MODEL --port $PORT ${SERVE_ARGS:-} > $OUT/server.log 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  grep -q "Uvicorn running" $OUT/server.log && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -30 $OUT/server.log; exit 1; }
  sleep 5
done
PIDS=()
for s in $(seq 0 $((NSHARDS - 1))); do
  (
    D=$OUT/shard_$s; mkdir -p $D
    # Private Warp/CuRobo kernel cache per client: concurrent compiles into one cache race and
    # corrupt it, after which planner setup fails on every seed.
    export XDG_CACHE_HOME=$C/xdg_runs/job${SLURM_JOB_ID:-local}_s$s; mkdir -p $XDG_CACHE_HOME
    sleep $((s * 15))
    for i in "${!TASKS[@]}"; do
      [ $((i % NSHARDS)) -eq $s ] || continue
      T=${TASKS[$i]}
      echo "[$(date)] start $T" >> $D/progress.txt
      $R/envs/robotwin/bin/python -u $R/scripts/robotwin_client.py --host 127.0.0.1 --port $PORT \
        --eval_log_dir $D --output_path $D --num_episodes $EPISODES --seed ${EVAL_SEED:-0} \
        --task_name $T --task_config $CFG > $D/client_$T.log 2>&1 || echo "[$(date)] FAILED $T" >> $D/progress.txt
      echo "[$(date)] done $T $(grep -o "\"sim/$T\": [0-9.]*" $D/perc.json 2>/dev/null | tail -1)" >> $D/progress.txt
    done
  ) &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait $pid || true; done
kill -TERM $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true
cat $OUT/shard_*/perc.json 2>/dev/null | grep -o '"sim/[^"]*": [0-9.]*' | sed 's/"sim\///; s/"://' | sort > $OUT/per_task.txt || true
awk '{n++; t+=$2} END {if (n) printf "RESULT %d tasks, mean success %.1f%%\n", n, t/n}' $OUT/per_task.txt | tee $OUT/result.txt
