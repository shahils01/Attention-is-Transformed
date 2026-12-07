# Official GLUE test scores for every pretraining seed (started 2026-12-07)

**Purpose.** Report the official GLUE test score as a mean over three pretraining encoders per method, not a single encoder. This was decided on 2026-12-07, after only the paper encoders' scores were known (LU 70.2, MHA 70.3, GQA 70.3, MQA 69.0, Collaborative MHA 68.9). Every encoder that has a complete five-seed GLUE sweep is submitted, whatever its score. gluebenchmark.com limits submissions per day, so uploads are spread over several days.

**Procedure.** Identical to the earlier submissions:
- **Checkpoint per task:** the best-validation run among fine-tuning seeds 42–46, at the learning rate selected from the seed 42–44 mean. The seed 45–46 runs come from each sweep's `finals.txt`.
- **WNLI:** the fixed run.
- **AX:** predicted by MNLI's checkpoint.
- **Check before predicting:** each selected checkpoint is reloaded and must reproduce its trainer validation score within 0.005 (`VALIDATION_REPRODUCED`).

**Code.** The code is the LU package from `../bert_lu_glue_palmetto_20261206/official/`, generalised to any method and seed:
- `resolve_checkpoints.py` takes the run prefix, method and pretraining seed. It accepts both `finals.txt` layouts and checks that each run's encoder path names the seed.
- `verify_validation.py` expects 0 replaced layers for MHA and 12 otherwise.
- `generate_official_glue_submission.py` differs from the LU copy only in allowing `mha` and `collaborative` as `--method`.

`package_official.slurm` runs the three steps for one encoder and writes to `/scratch/shahils/glue_official_multiseed_20261207/out/<method>_s<seed>/`. Its inputs are `METHOD`, `PSEED`, `RUNS`, `FINALS` and `PREFIX`.

## Encoders

| Method | Seed | GLUE sweep | Package job | Official test score |
|---|---|---|---|---|
| GT-MHA (LU) | 42 | Palmetto (`bert_lu_glue_palmetto_20261206`) | 22180340 | 70.2 |
| GT-MHA (LU) | 43 | Palmetto | 22197859 | pending |
| GT-MHA (LU) | 44 | Palmetto | 22197860 | pending |
| MHA | 42 | Palmetto (`bert_baseline_glue_palmetto_20261206`) | 22197861 | pending |
| MHA | 43 | Palmetto | 22197862 | pending |
| MHA | 44 | GH200 sweep (paper encoder) | earlier | 70.3 |
| Collaborative MHA | 42 | Palmetto | 22197863 (after finals 22184545) | pending |
| Collaborative MHA | 43 | GH200 sweep (paper encoder) | earlier | 68.9 |
| Collaborative MHA | 44 | Palmetto | 22197864 (after finals 22184545) | pending |
| GQA | 42 | GH200 sweep (paper encoder) | earlier | 70.3 |
| GQA | 43 | pretraining 22197886 (done), then a Palmetto sweep (22199685–22199688, `bert_gqa_mqa_glue_palmetto_20261207`) | later | pending |
| GQA | 44 | Palmetto sweep (22197901–22197904) | later | pending |
| MQA | 42 | earlier sweep not found on DeltaAI; new Palmetto sweep (22198871–22198874) | earlier | 69.0 (fine-tuning runs not found); new package possible after the sweep |
| MQA | 43 | pretraining 22197887, then a Palmetto sweep | later | pending |
| MQA | 44 | pretraining 22197888, then a Palmetto sweep | later | pending |

**Coverage.** The user asked on 2026-12-07 to pretrain the missing encoders too, so every method will have seeds 42–44 (`../bert_gqa_mqa_pretrain_palmetto_20261207`).
