"""Verify immutable launch bytes, CPU receipt, runtime, and dataset identity."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(source, task, gpu=False, require_cpu=True):
    manifest=source/'source_manifest.json'
    for name,expected in json.loads(manifest.read_text()).items():
        assert sha(source/name)==expected, 'Source bytes differ: '+name
    for name in ('train.slurm','cpu_tests.slurm'):
        assert sha(task/name)==sha(source/'launch'/name), 'Slurm launcher bytes differ: '+name
    sys.path.insert(0,str(source/'src'))
    sys.path.insert(0,str(source))
    from experiments.pretrain_fineweb import load_config
    config=load_config(source/'config/gt_mha_lu_seed0.json')
    model,data,training=(config[x] for x in ('model','data','training'))
    assert model['attention_type']=='gt_mha_lu' and model['seed']==0
    assert model['num_base_heads']==4 and model['lu_init_scale']==0.02 and model['fuse_lu_queries'] is True
    for name,value in {'d_model':2048,'n_layers':24,'n_heads':16,'ffn_dim':8192,
                       'vocab_size':50257,'max_seq_len':2048,'dropout':0.0}.items():
        assert model[name]==value,(name,model[name])
    assert training['world_size']==4 and training['grad_accum_steps']==16 and training['micro_batch_size']==4
    assert training['world_size']*training['micro_batch_size']*training['grad_accum_steps']==256
    assert data['seq_len']==2048 and data['train_target_tokens']==29_999_999_999
    assert training['precision']=='bf16' and training['tf32'] is False
    root=Path(data['root'])
    metadata=json.loads((root/'dataset_metadata.json').read_text())
    assert metadata['dataset_fingerprint_sha256']==data['expected_fingerprint']
    ready=json.loads((root/'READY.json').read_text())
    assert ready['all_final_shards_verified'] is True
    assert ready['dataset_fingerprint_sha256']==data['expected_fingerprint']
    for name,key in [('protocol.json','protocol_sha256'),('tokenizer.json','tokenizer_sha256')]:
        assert sha(root/name)==metadata[key]
    runtime=json.loads(Path('/scratch/shahils/lgma_jobs/fineweb_1p3b_30b_20261106/runtime_ready.json').read_text())
    assert runtime['status']=='passed'
    for name,version in runtime['packages'].items():
        assert importlib.metadata.version(name)==version,(name,version)
    if require_cpu:
        receipt=json.loads((task/'cpu_ready.json').read_text())
        assert receipt['status']=='passed'
        assert receipt['source_manifest_sha256']==sha(manifest)
        assert receipt['config_sha256']==sha(source/'config/gt_mha_lu_seed0.json')
        assert receipt['wandb_access'] is True and receipt['global_sequences_per_update']==256
    if gpu:
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count()==4
        devices=[torch.cuda.get_device_name(i) for i in range(4)]
        assert all('H200' in name for name in devices),devices
        assert all(torch.cuda.get_device_properties(i).total_memory>130*2**30 for i in range(4))
    print(json.dumps({'stage':'launch_identity_verified','gpu':gpu,'source':str(source),
                      'config_sha256':sha(source/'config/gt_mha_lu_seed0.json')}),flush=True)
    return config

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--task',type=Path,required=True)
    parser.add_argument('--gpu',action='store_true')
    args=parser.parse_args()
    verify(args.source,args.task,args.gpu)
