"""Receipts must reject corruption, stale allocations, and premature endpoints."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('mla_status',Path(__file__).with_name('check_run_status.py'))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)
        (self.run/'checkpoints').mkdir()
        self.checkpoint=self.run/'checkpoints/step_000000008.pt'
        self.checkpoint.write_bytes(b'committed checkpoint fixture')
        self.pointer={'path':self.checkpoint.name,'sha256':hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
                      'completed_updates':8}
        self.status={'state':'checkpointed_stop','reason':'deadline','job_id':'123','launch_id':'unique-a',
                     'checkpoint_index':self.pointer,'completed_updates':8,'consumed_targets':8*524288,
                     'identity_sha256':'frozen-identity'}
        self.save()

    def save(self):
        (self.run/'checkpoints/latest.json').write_text(json.dumps(self.pointer))
        (self.run/'run_status.json').write_text(json.dumps(self.status))

    def test_current_allocation_can_requeue_and_stale_cannot(self):
        with patch.dict(os.environ,SLURM_JOB_ID='123',GT_MHA_LAUNCH_ID='unique-a'):
            module.validate(self.run,stopped=True)
        with patch.dict(os.environ,SLURM_JOB_ID='123',GT_MHA_LAUNCH_ID='unique-b'):
            with self.assertRaises(AssertionError): module.validate(self.run,stopped=True)

    def test_corrupted_checkpoint_cannot_requeue(self):
        self.checkpoint.write_bytes(b'partial overwrite')
        with patch.dict(os.environ,SLURM_JOB_ID='123',GT_MHA_LAUNCH_ID='unique-a'):
            with self.assertRaises(AssertionError): module.validate(self.run,stopped=True)

    def test_endpoint_requires_exact_exposure_and_milestone(self):
        with self.assertRaises(AssertionError): module.validate(self.run,complete=True)
        self.pointer['completed_updates']=38147
        self.status.update(state='bounded_stop',reason='max_updates',completed_updates=38147,
                           consumed_targets=20_000_014_336)
        self.save()
        with self.assertRaises(AssertionError): module.validate(self.run,complete=True)
        (self.run/'milestones').mkdir()
        (self.run/'milestones/targets_020000000000.pt').write_bytes(b'endpoint model fixture')
        module.validate(self.run,complete=True)
        module.validate(self.run,complete=True)
        self.assertTrue((self.run/'COMPLETED_20B.json').is_file())

if __name__=='__main__': unittest.main()
