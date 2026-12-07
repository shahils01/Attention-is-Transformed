# Pretraining the missing GQA and MQA encoders on Palmetto (submitted 2026-12-07)

**Purpose.** These runs give GQA and MQA three pretraining encoders each, like MHA, Collaborative MHA and LU, for official GLUE test scores averaged over pretraining seeds (`../glue_official_multiseed_20261207`). The user asked for them on 2026-12-07. Existing encoders: GQA seeds 42 and 44 (anayak2), MQA seed 42 (arai3). Missing: GQA seed 43 and MQA seeds 43 and 44.

## Protocol

The arguments are those saved by the existing encoders (`refs/gqa_s44_manifest.json`, `refs/mqa_s42_manifest.json`), launched as in `deltaai/train_bert_mlm_gh200x4.slurm`:
- Model: BERT-base, random initialization, trained with `experiments/train_bert_mlm.py`.
- Attention: GQA with 4 KV heads, or MQA. Eager (no SDPA), no fused QKV, paper checks on.
- Data: WikiText-103-raw-v1; sequence length 128; masking 0.15 with fixed validation masking (seed 17029).
- Optimisation: 4 GPUs × 32 per device × accumulation 2 = global batch 256; lr 5e-5; warmup 10k; weight decay 0.01; 100k steps; bf16 with gradient checkpointing.
- Logging and saving: eval every 1,000 steps; save every 1,000 steps, keeping 3.

**Environment.** The Palmetto BERT setup is reused: source revision 9b72635, the venv, the WikiText-103 copy and the bert-base-uncased config, all sha-checked by `common.sh` at the start of each job. The data loader uses 4 workers, as the original runs did. Logging goes nowhere (`--report-to none`) instead of to wandb.

**Hardware.** The job asks for any Palmetto node with 4 A100, L40S, H100 or H200 GPUs; the existing encoders used 4 GH200s on DeltaAI. Mixed hardware is accepted and will be footnoted.

**Checks** (`check_run.py`):
1. **Before training.** The first 1,000 steps of an existing encoder (GQA seed 44 or MQA seed 42) are rerun with the same launch line. The rerun must match that encoder's logged train loss within 0.05 at every 100 steps, and its step-1,000 eval loss within 0.03. Otherwise the job stops before training.
2. **After training.** The saved arguments must equal the reference encoder's except for the seed, paths, run name and logging target. The run must end at step 100,000 and epoch 27.90957 (the same packed data as every other encoder), and must contain `bert_gt_mha_manifest.json` and `gt_mha_state_dict.pt` for GLUE loading.

A preempted job is requeued and resumes from its newest complete checkpoint.

## Jobs

| Job | Encoder | Result |
|---|---|---|
| 22197886 | GQA seed 43 (`bert_base_gqa_kv4_random_seed43_v1`) | 4× L40S (node0498). Reference check passed: the GQA seed-44 rerun matched within 0.0007 train loss at every 100 steps (step 1,000: 7.5158 vs 7.5155), and its eval loss at 1,000 was 7.3283 vs 7.3278 (`REFERENCE_REPRODUCED`). Training ran 2026-12-07 11:06–14:06 EST (10,742 s, 9.3 steps/s). `FINAL_CHECK_PASSED`: arguments equal the reference's except the allowed set, epoch 27.90957, step 100,000. MLM eval loss at 100k 2.1618 (GQA seed 42: 2.145; seed 44: 2.1501). Self-attention parameters 11,811,840, as in the reference. Copied to the GLUE folder as `models/gqa_s43` (sha256 checked; state `f8cd4ef7…`) |
| 22197887 | MQA seed 43 (`bert_base_mqa_kv1h12_random_seed43_v1`) | queued |
| 22197888 | MQA seed 44 (`bert_base_mqa_kv1h12_random_seed44_v1`) | queued |

Outputs: `/scratch/shahils/bert_gqa_mqa_pretrain_palmetto_20261207/runs/`. Expected time is about 3.6 h on 4 GH200s (GQA seed 44's runtime), so roughly 8–12 h on 4 A100s.
