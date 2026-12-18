"""Call original training CLI; atomically publish metadata and policy bytes.

Only persistence is wrapped. The original trainer, model, optimizer, RNG and
numerical code are used verbatim. The temp policy retains its original basename
because torch.save uses it in the inner archive; final/grid byte equality is
an original scientific validation requirement.
"""
import os
from pathlib import Path
import sys
import tempfile
import json

sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dreamnav_finish.archive import atomic_json
from dreamnav import bptt_study, policy

original_save_policy=policy.save_policy

def atomic_policy(path,*args,**kwargs):
    path=Path(path)
    with tempfile.TemporaryDirectory(prefix='.policy-writing-',dir=str(path.parent)) as temp:
        staged=Path(temp)/path.name
        original_save_policy(staged,*args,**kwargs)
        with staged.open('rb') as f: os.fsync(f.fileno())
        os.replace(staged,path)

# These are the only functions intercepted. Do not modify original source files.
bptt_study.save_json=atomic_json
policy.save_policy=atomic_policy
if __name__=='__main__':
    bptt_study.main()
