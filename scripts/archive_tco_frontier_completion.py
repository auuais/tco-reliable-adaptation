"""Archive the nine longer-deadline runs or restore their verified bundle into another directory."""
import argparse
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import archive_tco_fixed_camera as archive
from report_tco_frontier_completion import case
from tco_frontier_completion import PRIVATE, PUBLIC, ROSTER, SOURCES, committed, need, read, seal, sha


MIRROR = Path('E:/ResearchData/TCO/research_results/tco_frontier_v1/completion_sensitivity')
ROWS = PUBLIC/'gpu_rows.json'
RECEIPT = PUBLIC/'completion_archive.json'
SNAPSHOT = MIRROR/'snapshots/completion_archive.json'


def source_inventory():
    # The scorer publishes only after every original triggered triplet is terminal.
    # Check its public output first: an active worker's directory must never be scanned here.
    if not ROWS.is_file():
        raise RuntimeError('Waiting for published supplemental scores; no case or mirror files inspected.')
    committed(ROSTER,ROWS)
    score,plan=read(ROWS),read(ROSTER)
    roster_hash=sha(ROSTER)
    ids={j['id'] for j in plan['jobs']}
    need(len(ids)==len(plan['jobs'])==9 and score['registration_sha256']==roster_hash and
         score['rental_compute_usd']==0 and {r['id'] for r in score['rows']}==ids and
         all(r['status'] in ('completed','timeout','oom') for r in score['rows']),
         'Supplemental score release lacks nine registered terminal model jobs')
    need({p.name for p in (PRIVATE/'cases').iterdir() if p.is_dir()}==ids and
         {p.stem for p in (PRIVATE/'quiet').glob('*.json')}==ids,'Case or quiet-host inventory differs')
    delivered={};terminals={}
    for job in plan['jobs']:
        name=job['id']; worker=SOURCES[job['arm']][3]
        obs=case(job,PRIVATE,score['rows'],plan['evaluation'],ROSTER,worker,PRIVATE/'quiet'/(name+'.json'))
        need(len(obs['attempts'])==1,'Expected one and only one attempt for '+name)
        attempt=obs['attempts'][0]
        terminals[name]=dict(status=obs['terminal'],terminal_sha256=attempt['receipt_sha256'],
                             quiet_host_sha256=obs['quiet_host_sha256'])
        if obs['terminal']=='completed':
            model=PRIVATE/'cases'/name/'attempt01/model'
            rec=read(model/'complete.json')
            need(sha(model/'prediction.npz')==rec['predictions_sha256'] and sha(model/'readouts.npz')==rec['readouts_sha256'],
                 'Delivered surface payload differs from its sealed hashes: '+name)
            delivered[name]=dict(complete_sha256=sha(model/'complete.json'),predictions_sha256=rec['predictions_sha256'],
                                 readouts_sha256=rec['readouts_sha256'])
    locations={ROSTER:'manifests/'+ROSTER.name,ROWS:'results/gpu_rows.json'}
    with patch.multiple(archive,PRIVATE=PRIVATE,STAGES=(*archive.STAGES,'quiet')):
        locations.update({source:'evidence/'+source.relative_to(PRIVATE).as_posix() for source in archive.archive_paths()})
    return locations,terminals,delivered


def make_archive(check_only):
    locations,terminals,delivered=source_inventory()
    if check_only:
        print('Ready to archive',len(terminals),'terminal jobs and',len(delivered),'delivered models; nothing copied.')
        return
    files={}
    with patch.object(archive,'MIRROR',MIRROR):
        for source,rel in locations.items():
            digest=sha(source)
            archive.mirror_file(source,Path(rel),digest)
            files[rel]=dict(sha256=digest,bytes=source.stat().st_size)
    seal(SNAPSHOT,dict(registration_sha256=sha(ROSTER),released_scores_sha256=sha(ROWS),terminals=terminals,
                       delivered_models=delivered,files=files,rental_compute_usd=0))
    record=dict(snapshot_sha256=sha(SNAPSHOT),registration_sha256=sha(ROSTER),released_scores_sha256=sha(ROWS),
                files=len(files),bytes=sum(f['bytes'] for f in files.values()),registered_jobs=len(terminals),
                terminals=terminals,delivered_models=delivered,verified_disks=['C:','E:'],rental_compute_usd=0)
    seal(RECEIPT,record)
    print('Verified',len(files),'files;',len(delivered),'of',len(terminals),'models delivered.')


def restore(destination):
    compact=read(RECEIPT)
    need(sha(SNAPSHOT)==compact['snapshot_sha256'],'Mirror manifest differs from the recovery receipt')
    doc=read(SNAPSHOT)
    target=destination.resolve()
    # A recovery can resume in its own target while unrelated existing directories stay untouched.
    marker=target/'.completion_restore.json'
    identity=dict(snapshot_sha256=compact['snapshot_sha256'])
    if target.exists() and (not marker.is_file() or read(marker)!=identity):
        raise ValueError('Choose a new restoration directory, or its matching interrupted restoration')
    if target==MIRROR.resolve() or target.is_relative_to(MIRROR.resolve()):
        raise ValueError('Restore to a directory outside the source bundle')
    locations=[]
    for name,item in doc['files'].items():
        rel=PurePosixPath(name)
        need(not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name and
             len(rel.parts)>1 and rel.parts[0] in ('evidence','manifests','results'),'Invalid archive member name')
        source=MIRROR/Path(*rel.parts)
        need(source.is_file() and source.stat().st_size==item['bytes'] and sha(source)==item['sha256'],
             'Cannot restore damaged mirror member: '+name)
        locations.append((source,Path(*rel.parts),item['sha256']))
    seal(marker,identity)
    with patch.object(archive,'MIRROR',target):
        for source,rel,digest in locations:
            archive.mirror_file(source,rel,digest)
    print('Restored and verified',len(locations),'files in',target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('check',help='Validate coverage and source-to-score bindings without copying.')
    sub.add_parser('archive',help='Verify C: evidence and mirror the full recovery bundle to E:.')
    sub.add_parser('restore',help='Recover all bundle members in a new directory.').add_argument('destination',type=Path)
    args=parser.parse_args()
    if args.action=='restore':
        restore(args.destination)
    else:
        make_archive(args.action=='check')
