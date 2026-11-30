#!/bin/bash
# One cycle, run from the workstation: copy the BERT LU runs' small JSON files (run metadata and the
# newest complete checkpoint's trainer_state.json) from DeltaAI to Palmetto scratch, then submit the
# CPU-only upload job there. Prints the Palmetto job id. Exit 3 = all three seeds finished.
set -euo pipefail
DELTA=(ssh -S /tmp/anayak2-deltaai.sock -o BatchMode=yes -o ConnectTimeout=20 deltaai)
PALMETTO=(ssh -S /tmp/shahils-palmetto.sock -o BatchMode=yes -o ConnectTimeout=20 palmetto)
B=/scratch/shahils/bert_lu_wandb_backfill
"${DELTA[@]}" 'set -e; cd /work/hdd/bicn/anayak2/lgma_runs; files=()
for s in 42 43 44; do d=bert_base_lu_wikitext103_seed${s}_v1; [ -s $d/bert_lu_run.json ] || continue
  files+=($d/bert_lu_run.json)
  for f in $d/bert_lu_finished.json $d/trainer_state.json; do if [ -s $f ]; then files+=($f); fi; done
  c=$(ls -d $d/checkpoint-*/bert_lu_complete.json 2>/dev/null | sort -t- -k2 -n | tail -1)
  if [ -n "$c" ]; then files+=($c ${c%/*}/trainer_state.json); fi
done; tar czf - "${files[@]}"' | "${PALMETTO[@]}" "mkdir -p $B/runs $B/logs && tar xzf - -C $B/runs"
"${PALMETTO[@]}" "cd $B && sbatch --parsable upload.slurm 2>/dev/null; ls runs/*/bert_lu_finished.json 2>/dev/null | wc -l" | {
  read -r job; read -r finished; echo "job $job finished_seeds $finished"; [ "$finished" -lt 3 ] || exit 3; }
