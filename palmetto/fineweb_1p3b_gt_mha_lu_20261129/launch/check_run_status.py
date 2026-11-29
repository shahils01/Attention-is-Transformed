"""Authenticate the committed stop or the frozen 20B endpoint before requeue."""
import argparse
import hashlib
import json
import os
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def validate(run, complete=False, stopped=False):
    status=json.loads((run/'run_status.json').read_text())
    if complete:
        assert status['state']=='bounded_stop' and status['reason']=='max_updates'
        assert status['completed_updates']==38147 and status['consumed_targets']==20_000_014_336
    if stopped:
        assert status['state']=='checkpointed_stop'
        assert str(status['job_id'])==os.environ['SLURM_JOB_ID']
        assert status['launch_id']==os.environ['GT_MHA_LAUNCH_ID']
    pointer=json.loads((run/'checkpoints/latest.json').read_text())
    checkpoint=run/'checkpoints'/pointer['path']
    assert checkpoint.resolve().parent==(run/'checkpoints').resolve()
    assert checkpoint.is_file() and digest(checkpoint)==pointer['sha256']
    assert status['checkpoint_index']==pointer
    assert status['completed_updates']==pointer['completed_updates']
    assert status['consumed_targets']==status['completed_updates']*524288
    if complete:
        milestone=run/'milestones'/'targets_020000000000.pt'
        assert milestone.is_file()
        result={'state':'completed_20b','completed_updates':38147,'consumed_targets':20_000_014_336,
                'identity_sha256':status['identity_sha256'],'checkpoint':pointer,
                'milestone':str(milestone),'milestone_sha256':digest(milestone),
                'schedule_horizon_targets':29_999_999_999}
        receipt=run/'COMPLETED_20B.json'
        if receipt.exists(): assert json.loads(receipt.read_text())==result
        else:
            temp=receipt.with_suffix('.json.tmp')
            temp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
            temp.replace(receipt)
    return status

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--require-complete',action='store_true')
    group.add_argument('--require-checkpointed-stop',action='store_true')
    args=parser.parse_args()
    try:
        print(json.dumps(validate(args.run,args.require_complete,args.require_checkpointed_stop)))
    except (OSError,ValueError,KeyError,AssertionError) as error:
        print('No authenticated '+('20B endpoint' if args.require_complete else 'checkpointed stop')+': '+str(error))
        raise SystemExit(1)
