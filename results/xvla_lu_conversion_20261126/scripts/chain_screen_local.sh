#!/bin/bash
# chain_screen.sh DISTILL_LOG MARKER CHECKPOINT_NAME SCREEN_NAME : wait for a distillation, then screen it on a graphics GPU.
P=(ssh -S /tmp/shahils-palmetto.sock -o BatchMode=yes -o ConnectTimeout=20 palmetto)
W=/scratch/shahils/xvla_lu
LOG=$1; MARK=$2; CKPT=$3; NAME=$4
while true; do
  status=$("${P[@]}" "grep -c -E '$MARK' $W/logs/$LOG; grep -c -E 'Traceback|OutOfMemory' $W/logs/$LOG" 2>/dev/null | tr '\n' ' ')
  set -- $status
  [ "${1:-0}" -ge 1 ] && break
  [ "${2:-0}" -ge 1 ] && { echo "distillation failed:"; "${P[@]}" "grep -E 'Error|Traceback' $W/logs/$LOG | tail -3"; exit 1; }
  sleep 120
done
"${P[@]}" "grep -E 'held-out' $W/logs/$LOG | tail -1 | cut -c1-250"
for GPU in l40s a40; do
  "${P[@]}" "cd $W && nohup srun -A cuuser_yue6_imitation_learning_shahil -p interact -N1 -n1 -c12 --mem=24G --gpus=$GPU:1 -t 03:00:00 -J xvla-screen ./scripts/screen_job.sh $NAME $W/converted/$CKPT.pt > $W/logs/screen_$NAME.log 2>&1 < /dev/null & disown; sleep 1; echo submitted $NAME on $GPU"
  break
done
