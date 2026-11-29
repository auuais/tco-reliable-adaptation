"""Read an exact public score snapshot even after additional registered runs are published."""
import hashlib
import json
import subprocess

from tco_final_ln_protocol import ROOT


def snapshot(path, expected=None):
    current=path.read_bytes()
    digest=hashlib.sha256(current).hexdigest()
    if expected is None or digest==expected:
        return json.loads(current),digest
    relative=path.relative_to(ROOT).as_posix()
    history=subprocess.check_output(['git','log','--all','--format=%H','--',relative],cwd=ROOT,text=True).splitlines()
    for commit in history:
        record=subprocess.run(['git','show',commit+':'+relative],cwd=ROOT,capture_output=True)
        if record.returncode==0 and hashlib.sha256(record.stdout).hexdigest()==expected:
            return json.loads(record.stdout),expected
    raise ValueError('Cannot locate the exact public score snapshot '+expected+' for '+relative)
