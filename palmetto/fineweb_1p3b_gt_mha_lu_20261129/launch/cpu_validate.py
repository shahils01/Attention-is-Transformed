"""Run architecture/trainer tests and publish an immutable-source CPU gate."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from verify_launch import verify

source,task=map(Path,sys.argv[1:])
config=verify(source,task,require_cpu=False)
sys.path.insert(0,str(source/'src'))
import torch
from lgma.pretraining import build_pretraining_model,effective_model_manifest

job=os.environ['SLURM_JOB_ID']
report=task/('cpu_tests_'+job+'.xml')
tests=['tests/test_pretraining_lu.py','tests/test_pretraining.py','tests/test_pretraining_gqa.py']
assert all((source/name).is_file() for name in tests),tests
subprocess.run([sys.executable,'launch/test_launch.py'],cwd=source,check=True)
subprocess.run([sys.executable,'-m','pytest','-c','/dev/null',*tests,'-q','-p','no:cacheprovider',
                '--basetemp',str(task/('cpu_tmp_'+job)),'--junitxml',str(report)],cwd=source,check=True)
tree=ET.parse(report).getroot()
assert not list(tree.iter('failure')) and not list(tree.iter('error'))
cases=list(tree.iter('testcase'))
assert len(cases)>=20,len(cases)
names=[case.attrib['name'] for case in cases]
assert any('ddp_two_ranks' in name for name in names)
assert any('resume' in name for name in names)
assert any(name.startswith('test_lu_') for name in names)
assert any('test_lu_preserves_trainer' in name and 'ddp_two_ranks' in name for name in names)
with torch.device('meta'):
    model=build_pretraining_model(config['model'])
effective=effective_model_manifest(model,config['model'])
assert effective['tied_embeddings']
assert effective['parameter_count']==1_093_752_832,effective['parameter_count']
assert len(effective['layers'])==24
for block in model.blocks:
    attention=block.attn
    assert type(attention).__name__=='LieGeneratedMetricAttention' and attention.metric_mode=='lu'
    assert attention.num_heads==16 and attention.num_base_heads==4 and attention.generated_heads_per_base==4
    assert attention.base_dim==128 and attention.value_dim==128 and attention.value_transform=='none'
    assert attention.causal and attention.lu_lower.shape==(4,3,128*127//2)
attention_parameters=sum(p.numel() for block in model.blocks for p in block.attn.parameters())
assert attention_parameters==24*(3*2048*512+2048*2048+4*3*128*128),attention_parameters
# Persistent KV cache: one key and one value of width 128 per base, as in GQA with 4 KV heads.
cache=24*2*4*128
assert config['training']['world_size']*config['training']['micro_batch_size']*config['training']['grad_accum_steps']==256
# Confirm read-only access without disclosing credentials or creating a W&B run.
import wandb
next(iter(wandb.Api(timeout=30).projects(entity='i2rLAB')),None)
receipt={'status':'passed','job_id':job,'tests':len(cases),'skipped':len(list(tree.iter('skipped'))),
         'parameter_count':effective['parameter_count'],'attention_parameter_count':attention_parameters,
         'tied_embeddings':True,'cache_scalars_per_token_all_layers':cache,
         'global_sequences_per_update':256,'targets_per_update':524288,
         'config_sha256':hashlib.sha256((source/'config/gt_mha_lu_seed0.json').read_bytes()).hexdigest(),
         'source_manifest_sha256':hashlib.sha256((source/'source_manifest.json').read_bytes()).hexdigest(),
         'dataset_fingerprint':config['data']['expected_fingerprint'],'wandb_access':True,
         'torch':str(torch.__version__),'effective_model':effective}
temporary=task/'cpu_ready.json.tmp'
temporary.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
temporary.replace(task/'cpu_ready.json')
print(json.dumps({k:v for k,v in receipt.items() if k!='effective_model'}),flush=True)
