"""Prepare independent SUN3D RGB-D spaces from Princeton's standardized release."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import re
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

from prepare_tco_six120_four import COUNT, MIN_PIXELS, PREP, PUBLIC, ROOT, NoSupport, centre, digested, packet, resize_geometry

import cv2
import numpy as np
from PIL import Image

from prepare_tco_final_ln_arkit import adjacency
from prepare_tco_final_ln_data import ARCHIVE
from tco_final_ln_protocol import read, seal, sha
from tco_hypersim_range import RangeFile


DATASET = 'sun3d'
PUBLISHER = 'https://sun3d.cs.princeton.edu'
FORMAT = 'https://3dmatch.cs.princeton.edu/'
ZIP_BASE = 'https://3dvision.princeton.edu/projects/2016/3DMatch/downloads/rgbd-datasets/'
ARCHIVE_NAME = r'sun3d-([a-z0-9_]+)-([a-z0-9_-]+)\.zip'
MEDIA_NAME = re.compile(r'/frame-(\d{6})\.(color\.png|depth\.png|pose\.txt)$')
SOURCE = PREP / DATASET / 'publisher'
RELEASE = PUBLIC / f'{DATASET}_release.json'
PROTOCOL = ('Real SUN3D RGB-D indoor spaces. Princeton 3DMatch packages synchronized 24-bit RGB '
            'and aligned 16-bit Kinect axial depth in millimetres, calibrated intrinsics and per-frame '
            'camera-to-world poses from RGB-D registration. Positive released measurements are '
            'unprojected into metric world XYZ. Registration poses are estimates.')


class PrincetonRange(RangeFile):
    def __init__(self, url):
        io.RawIOBase.__init__(self)
        if not url.startswith(ZIP_BASE) or not re.fullmatch(ARCHIVE_NAME, url.removeprefix(ZIP_BASE)):
            raise ValueError('Unregistered Princeton archive URL')
        self.url = url
        headers = {'Accept-Encoding': 'identity'}
        with urlopen(Request(url, method='HEAD', headers=headers), timeout=30) as origin:
            self.length = int(origin.headers['Content-Length'])
            self.etag = origin.headers['ETag']
        if not self.etag or self.length <= 0:
            raise ValueError('Unidentified Princeton ZIP source')
        self.pos = self.received = self.requests = 0


def public_bytes(url, name):
    path = SOURCE / name
    if not path.is_file():
        with urlopen(url, timeout=45) as stream:
            payload = stream.read(2 * 1024**2 + 1)
        if not payload or len(payload) > 2 * 1024**2:
            raise ValueError('Unexpected Princeton public metadata size')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.partial')
        temporary.write_bytes(payload)
        temporary.replace(path)
    return path


def inventory():
    package_index = public_bytes(FORMAT, '3dmatch.html')
    publisher_index = public_bytes(PUBLISHER + '/SUN3Dv1.txt', 'SUN3Dv1.txt')
    native_names = set(publisher_index.read_text(encoding='utf-8-sig').splitlines())
    listed = re.findall(r'href="http://3dvision\.princeton\.edu/projects/2016/3DMatch/downloads/rgbd-datasets/(' + ARCHIVE_NAME + r')"',
                        package_index.read_text(encoding='utf-8'))
    if not listed:
        raise ValueError('Princeton no longer enumerates standardized SUN3D archives')
    prior_paths = [ROOT / scope for scope in ('manifests', 'results', 'reports', 'docs', 'runs')] + [ARCHIVE]
    search = subprocess.run(['rg', '-l', '--no-ignore', '-g', f'!**/{PUBLIC.name}/**',
                             '-g', '*.json', '-g', '*.csv', '-g', '*.md', '-g', '*.jsonl', '-g', '*.txt',
                             r'(?i)sun3d|brown_bm_[0-9]+|harvard_c[0-9]+|hotel_umd|mit_76_studyroom',
                             *map(str, prior_paths)], capture_output=True, check=False, text=True, encoding='utf-8')
    if search.returncode not in (0, 1):
        raise RuntimeError(search.stderr)
    history = subprocess.run(['git', 'log', '--all', '--format=%H', '-G', r'sun3d[-/]|SUN3D[-/]', '--',
                              'manifests', 'results', 'reports', 'runs'], cwd=ROOT, capture_output=True,
                             check=True, text=True)
    prior = {Path(name): Path(name).read_text(encoding='utf-8-sig', errors='replace').casefold()
             for name in search.stdout.splitlines() if name}
    grouped, rejected = {}, []
    for filename, site, sequence in listed:
        canonical = f'{site}/{sequence}'
        if canonical not in native_names:
            rejected.append([canonical, 'Unverified original SUN3Dv1 source identity'])
            continue
        aliases = [canonical.casefold(), filename.removesuffix('.zip').casefold()]
        exposure = [str(p) for p, text in prior.items() if any(a in text for a in aliases)]
        if exposure:
            rejected.append([canonical, exposure])
            continue
        grouped.setdefault(site, []).append((site, sequence, filename))
    record = dict(publisher_roster_sha256=sha(publisher_index), publisher_archive_index_sha256=sha(package_index),
                  grouped_candidates=list(grouped.values()), excluded=rejected,
                  history_commits=sorted(set(history.stdout.splitlines())),
                  prior_matches={str(p): sha(p) for p in prior}, source_query_roots=list(map(str, prior_paths)))
    # Normalize tuple values before immutable JSON comparison on restart.
    record['grouped_candidates'] = [[list(row) for row in group] for group in grouped.values()]
    seal(PUBLIC / DATASET / 'inventory.json', record)
    return record


def poses_and_frames(archive, tracks):
    for track, by_frame in sorted(tracks.items()):
        complete = {i for i, members in by_frame.items() if len(members) == 3}
        if len(complete) < 5:
            continue
        poses = {}
        start0, end = min(complete), max(complete)
        for start in range(start0, min(end, start0 + 360), 30):
            for stride in (12, 20, 32, 48):
                frames = [start + i * stride for i in range(5)]
                if not set(frames) <= complete:
                    continue
                for i in set(frames) - poses.keys():
                    raw = archive.read(by_frame[i]['pose.txt'])
                    c2w = np.loadtxt(io.BytesIO(raw))
                    if (c2w.shape != (4, 4) or not np.isfinite(c2w).all() or not np.allclose(c2w[-1], [0, 0, 0, 1])
                            or not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=2e-4)
                            or not abs(np.linalg.det(c2w[:3, :3]) - 1) <= 2e-4):
                        poses[i] = None
                    else:
                        poses[i] = (np.linalg.inv(c2w)[:3], digested(raw))
                if not all(poses[i] is not None for i in frames):
                    continue
                centers = np.stack([centre(poses[i][0]) for i in frames])
                movement = np.linalg.norm(np.diff(centers, axis=0), axis=1)
                if min(movement) <= .01 or not .06 <= np.linalg.norm(centers[-1]-centers[0]) <= 1.25:
                    continue
                yield track, frames, [by_frame[i] for i in frames], [poses[i] for i in frames]


def unproject(depth, intrinsic, extr):
    valid = (depth >= 200) & (depth <= 10000)
    y, x = np.nonzero(valid)
    pixels = np.column_stack((x, y, np.ones(len(x))))
    camera = (pixels @ np.linalg.inv(intrinsic).T) * (depth[valid, None].astype(float) * .001)
    world = np.zeros((*depth.shape, 3), np.float32)
    world[valid] = (camera - extr[:, 3]) @ extr[:, :3]
    return world, valid


def input_window(archive, members, poses, native):
    sources, arrays = [], []
    for source, (extr, pose_hash) in zip(members, poses):
        rgb, depth = (archive.read(source[key]) for key in ('color.png', 'depth.png'))
        with Image.open(io.BytesIO(rgb)) as im, Image.open(io.BytesIO(depth)) as dep:
            if im.size != dep.size or im.mode != 'RGB' or dep.mode not in ('I', 'I;16', 'I;16B', 'I;16L'):
                raise ValueError('Unexpected SUN3D paired RGB and metric depth lattice')
            color, intrinsic = resize_geometry(im, native)
            raw = cv2.resize(np.asarray(dep).astype(np.uint16), color.shape[-2:][::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        points, mask = unproject(raw, intrinsic, extr)
        if int(mask.sum()) < MIN_PIXELS:
            raise NoSupport('Insufficient reference coverage for one frame')
        arrays.append((color, extr, intrinsic, points, mask))
        sources.append(dict(rgb=digested(rgb), depth=digested(depth), pose=pose_hash, members=source))
    _, extrs, intrs, points, masks = zip(*arrays)
    try:
        overlap = adjacency(points, masks, extrs, intrs)
    except ValueError as exc:
        if str(exc) == 'Insufficient adjacent native LiDAR surface overlap':
            raise NoSupport('Insufficient adjacent measured surface overlap') from exc
        raise
    return sources, arrays, overlap


def prepare_one(site, trajectory, filename):
    with PrincetonRange(ZIP_BASE + filename) as origin, zipfile.ZipFile(origin) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Ambiguous SUN3D archive member')
        k_name, = [n for n in names if n.endswith('/camera-intrinsics.txt')]
        k_bytes = zf.read(k_name)
        native = np.loadtxt(io.BytesIO(k_bytes))
        if native.shape != (3, 3) or not np.isfinite(native).all() or np.linalg.det(native) <= 0:
            raise ValueError('Invalid SUN3D pins')
        tracks = defaultdict(lambda: defaultdict(dict))
        for name in names:
            hit = MEDIA_NAME.search(name)
            if hit:
                tracks[name[0:hit.start()]][int(hit[1])][hit[2]] = name
        for track, frames, members, poses in poses_and_frames(zf, tracks):
            try:
                sources, arrays, overlap = input_window(zf, members, poses, native)
                return packet(DATASET, site, f'sun3d/{site}/{trajectory}/{Path(track).name}', frames, sources, arrays,
                              dict(publisher_url=origin.url, publisher_etag=origin.etag, publisher_bytes=origin.length,
                                   publisher_sequence=f'{site}/{trajectory}', camera_intrinsics_sha256=digested(k_bytes),
                                   adjacent_50mm_agreement=overlap))
            except NoSupport:
                continue
    raise NoSupport('No complete pose-eligible five-view window with RGB and metric depth support')


def prepare_site(group):
    key = group[0][0]
    receipt = SOURCE / 'receipts' / (key + '.json')
    if receipt.exists():
        record = read(receipt)
        if record['selector_sha256'] != sha(__file__):
            raise ValueError(f'Prior packet belongs to a changed selector {receipt}')
        return record
    rejections = []
    for site, trajectory, filename in group:
        try:
            row = prepare_one(site, trajectory, filename)
        except NoSupport as exc:
            rejections.append([site, trajectory, str(exc)])
        except HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            rejections.append([site, trajectory, f'HTTP {exc.code}'])
        else:
            record = dict(row=row, rejected=rejections, selector_sha256=sha(__file__))
            seal(receipt, record)
            print('Prepared SUN3D', site, trajectory, row['frames'], row['valid_pixels'], flush=True)
            return record
    print('No usable SUN3D', key, rejections, flush=True)
    return dict(row=None, rejected=rejections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    audit = inventory()
    groups = audit['grouped_candidates']
    print('Eligible published SUN3D site IDs', [row[0][0] for row in groups], flush=True)
    rows, rejections, seen = [], [], set()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(prepare_site, groups):
            rejections.extend(result['rejected'])
            row = result['row']
            if row is None:
                continue
            rgb = set(row['rgb_sha256'])
            if seen & rgb:
                rejections.append([row['site_group'], row['room'], 'Duplicate RGB across sites'])
                continue
            seen.update(rgb)
            rows.append(row)
    if len(rows) < COUNT or len({row['site_group'] for row in rows}) != len(rows):
        raise ValueError(f'Insufficient distinct SUN3D sites, prepared {len(rows)}/{COUNT}')
    rows = rows[:COUNT]
    for row in rows:
        for role, key in (('model', 'input_file_sha256'), ('reference', 'reference_file_sha256')):
            path = PREP / DATASET / role / (row['slug'] + '.npz')
            if sha(path) != row[key]:
                raise ValueError(f'Packet changed {path}')
    selectors = [Path(__file__).resolve(), ROOT / 'scripts/prepare_tco_six120_four.py',
                 ROOT / 'scripts/tco_hypersim_range.py', PUBLIC / DATASET / 'inventory.json']
    seal(RELEASE, dict(dataset=DATASET, packets=(PREP / DATASET).as_posix(), windows=rows,
                       gt_protocol=PROTOCOL, original_source=PUBLISHER, standardized_source=FORMAT,
                       selectors={p.as_posix(): sha(p) for p in selectors},
                       selection_rule='One five-view set per SUN3Dv1 location prefix, in Princeton 3DMatch '
                                      'archive table order, testing fixed frame strides and minimum pose '
                                      'motion, coverage and adjacent measurement overlap before inference.',
                       rejections=rejections))
    print('Sealed', RELEASE, sha(RELEASE), flush=True)


if __name__ == '__main__':
    main()
