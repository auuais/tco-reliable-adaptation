"""Finish the unchanged interleave when an individual job exhausted its registered attempts."""
from types import SimpleNamespace
from unittest.mock import patch

import run_tco_frontier_paired_replications as queue
from tco_final_ln_protocol import read, seal, sha


def exhausted():
    screen,_=queue.pinned_comparator()
    stages={'control':(screen.PRIVATE,read(screen.LEDGER)),
            'candidate':(queue.projection.PRIVATE,read(queue.projection.REGISTER))}
    failures={}
    for pair in read(queue.ORDER)['pairs']:
        for item in pair['order']:
            private,registration=stages[item['role']]
            allowed=registration['evaluation']['retry_statuses']
            cap=registration['evaluation']['max_attempts']
            job,=[j for j in registration['jobs'] if j['id']==item['id']]
            paths=sorted((private/'cases'/job['id']).glob('attempt[0-9][0-9]'))
            if len(paths)!=cap or not all((p/'terminal.json').is_file() for p in paths):
                continue
            with patch.object(queue.gpu,'PRIVATE',private):
                observed=queue.gpu.terminal_rows(job)
            if all(r['status'] in allowed for _,r in observed):
                failures[job['id']]=[dict(attempt=r['attempt'],status=r['status'],terminal_sha256=sha(p/'terminal.json')) for p,r in observed]
    return failures


def remaining_schedule(failures):
    roster=read(queue.ORDER)
    for pair in roster['pairs']:
        pair['order']=[item for item in pair['order'] if item['id'] not in failures]
    return roster


def main():
    while True:
        failures=exhausted()
        if not failures:
            raise SystemExit('No exhausted registered job. Use the ordinary interleaved launcher.')
        public=queue.projection.PUBLIC
        seal(public/f'incomplete_paired_jobs_{len(failures)}.json',dict(failures=failures,
             ordered_roster_sha256=sha(queue.ORDER),rental_compute_usd=0,
             decision='Preserve the failed native or candidate slot as missing. Run all other jobs in their original order, with their existing settings and attempt limits.'))
        print('Retaining unavailable jobs:',', '.join(failures),flush=True)
        def read_original(path):
            return remaining_schedule(failures) if path==queue.ORDER else read(path)
        try:
            with patch.object(queue,'read',read_original):
                queue.run(SimpleNamespace(seed=None))
            return
        except RuntimeError:
            if len(exhausted())<=len(failures):
                raise


if __name__=='__main__':
    main()
