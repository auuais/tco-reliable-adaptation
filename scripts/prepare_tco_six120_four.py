"""Prepare one five-view window per previously unexposed ARKitScenes site."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import io
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
from urllib.error import HTTPError

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from PIL import Image

import prepare_tco_five_view_avg_lora as prior_panel
import prepare_tco_final_ln_arkit as arkit
import prepare_tco_frontier_fresh as arkit_remote
from prepare_tco_final_ln_data import array_signature, dense_reference, save_npz
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = 'tco_six120_v1'
DATA = Path('E:/ResearchData/TCO')
PREP = DATA / 'preparation' / STUDY
PUBLIC = ROOT / 'results' / STUDY
WIDTH = 518
COUNT = 20
MIN_PIXELS = 1000
DATASET = 'arkitscenes'
SOURCE = PREP / DATASET / 'publisher'
PROTOCOL = ('ARKitScenes Validation publisher synchronized RGB, per-frame pinhole, metric axial LiDAR depth '
            'and timestamped six-DoF poses. Foremost source sample per resized RGB pixel, world XYZ in metres. '
            'Published visit, explicit site and laser-scan keys identify groups; the panel uses one window per group.')


class NoSupport(ValueError):
    pass


def raster(size):
    w, h = size
    return WIDTH, 14 * round(WIDTH * h / w / 14)


def resize_geometry(image, intrinsic):
    size = raster(image.size)
    sx, sy = np.divide(size, image.size)
    affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    resample = Image.Resampling.LANCZOS if max(sx, sy) <= 1 else Image.Resampling.BICUBIC
    color = np.array(image.convert('RGB').resize(size, resample)).transpose(2, 0, 1).astype(np.float32) / 255
    return color, affine @ intrinsic


def digested(payload):
    return hashlib.sha256(payload).hexdigest()


def centre(extr):
    return -extr[:, :3].T @ extr[:, 3]


def stable_id(*parts):
    return '/'.join(map(str, parts))


def packet(dataset, site, trajectory, frames, source, data, details=None):
    rgbs = [x['rgb'] for x in source]
    if len(set(rgbs)) != 5 or len(set(frames)) != 5:
        raise NoSupport('Repeated source frame')
    images, extrs, intrs, points, masks = (np.stack(x) for x in zip(*data))
    images, extrs, intrs, points = (x.astype(np.float32) for x in (images, extrs, intrs, points))
    height, width = images.shape[-2:]
    if (images.shape != (5, 3, height, width) or width != WIDTH or height % 14 or min(height, width) < 14
            or extrs.shape != (5, 3, 4) or intrs.shape != (5, 3, 3) or points.shape != (5, height, width, 3)
            or masks.shape != (5, height, width) or masks.dtype != np.bool_ or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 1 or not np.isfinite(extrs).all() or not np.isfinite(intrs).all()
            or not np.allclose(extrs[:, :, :3] @ extrs[:, :, :3].transpose(0, 2, 1), np.eye(3), atol=2e-4)
            or not np.allclose(np.linalg.det(extrs[:, :, :3]), 1, atol=2e-4) or not np.isfinite(points).all()
            or not (intrs[:, [0, 1], [0, 1]] > 0).all() or np.any(points[~masks] != 0)):
        raise ValueError(f'Invalid packet geometry for {dataset} {trajectory} {frames}')
    counts = masks.sum(axis=(1, 2)).tolist()
    if min(counts) < MIN_PIXELS:
        raise NoSupport(f'Insufficient reference coverage {counts}')
    centers = np.stack([centre(e) for e in extrs]).astype(float)
    adj = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    if min(adj) <= 1e-6:
        raise NoSupport('Repeated camera centre')
    for i in range(5):
        world = points[i][masks[i]][::29].astype(float)
        z = (world @ extrs[i, 2, :3].astype(float)) + extrs[i, 2, 3]
        if not (z > 0).all():
            raise ValueError(f'Nonforward reference point in {dataset} {trajectory}')
    name = f'{trajectory}/{frames[0]}'
    slug = name.replace('/', '__').replace('.', '_')
    model = dict(images=images, extrs=extrs, intrs=intrs)
    truth = dict(pointclouds=points, valid_mask=masks)
    destination = PREP / dataset
    return dict(dataset=dataset, slug=slug, room=name, site_group=site, trajectory=trajectory,
                frames=frames, source_frame_ids=[stable_id(trajectory, frame) for frame in frames],
                raster=[height, width], rgb_sha256=rgbs, sources=source, valid_pixels=counts,
                endpoint_baseline_m=float(np.linalg.norm(centers[-1] - centers[0])),
                adjacent_baseline_m=adj.tolist(), source_context=details or {},
                input_sha256=array_signature(dict(rgb=images, poses=extrs, intrinsics=intrs)),
                reference_sha256=array_signature(dict(surface=points, mask=masks)),
                input_file_sha256=save_npz(destination / 'model' / (slug + '.npz'), model),
                reference_file_sha256=save_npz(destination / 'reference' / (slug + '.npz'), truth))


def candidates():
    splits, assets, laser, missing, metadata = prior_panel.discover()
    with patch.object(prior_panel, 'PUB', PUBLIC / DATASET), patch.object(prior_panel, 'PREP', PREP / DATASET), patch.object(prior_panel, 'STUDY', STUDY):
        proposed, _, _ = prior_panel.selection('arkit')
        proposed = list(proposed)
    groups = prior_panel.site_groups(assets, laser)
    known_videos = {prior_panel.number(row['video_id']): prior_panel.number(row['visit_id']) for row in (*splits, *assets)}
    prior_roots = [DATA / 'preparation', DATA / 'data/arkitscenes', DATA / 'archives']
    paths = prior_panel.list_rg(['rg', '--files', '--no-ignore', '--null', '-g', f'!**/{STUDY}/**', *map(str, prior_roots)])
    denied_videos = {int(part) for p in paths for part in p.parts if part.isdecimal() and int(part) in known_videos}
    denied_groups = {groups.get(known_videos[v], known_videos[v]) for v in denied_videos}
    grouped = {}
    for visit, video, group in proposed:
        if group not in denied_groups:
            grouped.setdefault(group, []).append((visit, video, group))
    prior = prior_panel.delivered()
    old_rgb = set().union(*(prior_panel.frame_hashes(row) for row in prior))
    audit = dict(publisher_metadata_sha256=metadata, cached_prior_video_ids=sorted(denied_videos),
                 cached_prior_site_groups=sorted(denied_groups), scanned_rgb_sha256=sorted(old_rgb),
                 prior_storage_roots=list(map(str, prior_roots)),
                 prior_exposure_sha256=sha(PUBLIC / DATASET / 'fresh_exposure.json'),
                 eligible_publisher_site_groups=len(grouped))
    seal(PUBLIC / DATASET / 'candidate_inventory.json', audit)
    return list(grouped.values()), old_rgb, audit


def decode_candidate(visit, video, group):
    raw_trajectory = arkit_remote.trajectory(video).read_bytes()
    poses, cv2_error = arkit.parse_trajectory(raw_trajectory.decode())
    with ExitStack() as stack:
        archives, descriptors = zip(*(stack.enter_context(arkit_remote.archive(video, b)) for b in arkit_remote.ARCHIVES))
        photos, calibs, depths = archives
        rgb = arkit.frame_members(photos, video, 'png')
        calib = arkit.frame_members(calibs, video, 'pincam')
        depth = arkit.frame_members(depths, video, 'png')
        valid = arkit.associations(rgb, depth, calib, poses)
        times, stride, _ = arkit.select_window(valid, poses)
        sources, arrays = [], []
        for t in times:
            intrinsic_time, pose_time = valid[t]
            data = dict(rgb=photos.read(rgb[t]), depth=depths.read(depth[t]), calibration=calibs.read(calib[intrinsic_time]))
            native_width, native_height, fx, fy, cx, cy = np.fromstring(data['calibration'].decode(), sep=' ')
            native = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            with Image.open(io.BytesIO(data['rgb'])) as im, Image.open(io.BytesIO(data['depth'])) as dep:
                if im.size != dep.size or im.size != (native_width, native_height):
                    raise ValueError('ARKitScenes publisher image and calibration dimensions disagree')
                color, intrinsic = resize_geometry(im, native)
                raw = np.asarray(dep)
            pose = poses[pose_time]
            try:
                points, mask, error = dense_reference(raw, native, intrinsic, color.shape[-2:][::-1], np.linalg.inv(pose))
            except ValueError as exc:
                if str(exc) == 'No projected reference points':
                    raise NoSupport(str(exc)) from exc
                raise
            arrays.append((color, pose[:3], intrinsic, points, mask))
            sources.append(dict(**{k: digested(v) for k, v in data.items()}, timestamp_ms=t,
                                intrinsic_ms=intrinsic_time, pose_ms=pose_time, max_correspondence_px=error))
    return packet(DATASET, group, f'arkit/{visit}/{video}', times, sources, arrays,
                  dict(visit=visit, video=video, split=arkit_remote.SPLIT, publisher_revision=arkit.REVISION,
                       trajectory_sha256=digested(raw_trajectory), pose_rotation_check_max_error=cv2_error,
                       stride=stride, archives=dict(zip(arkit_remote.ARCHIVES, descriptors))))


def prepare_site(candidates):
    group = candidates[0][2]
    receipt = SOURCE / 'receipts' / f'{group}.json'
    if receipt.exists():
        record = read(receipt)
        if record['selector_sha256'] != sha(__file__):
            raise ValueError(f'Site receipt references changed selector {receipt}')
        return record
    rejections = []
    for visit, video, group in candidates:
        try:
            row = decode_candidate(visit, video, group)
        except HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            rejections.append([visit, video, f'HTTP {exc.code}'])
        except ValueError as exc:
            if not isinstance(exc, NoSupport) and str(exc) not in (
                'No five-view window from the registered time/pose rules', 'Missing registered public asset',
            ):
                raise
            rejections.append([visit, video, str(exc)])
        else:
            record = dict(row=row, rejected=rejections, selector_sha256=sha(__file__))
            seal(receipt, record)
            print('Prepared', group, visit, video, row['valid_pixels'], flush=True)
            return record
    print('No eligible ARKitScenes window', group, rejections, flush=True)
    return dict(row=None, rejected=rejections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', action='store_true')
    parser.add_argument('--workers', type=int, default=10)
    options = parser.parse_args()
    sites, prior_rgb, audit = candidates()
    print('Eligible ARKitScenes groups', len(sites), 'first site components', sites[:22], flush=True)
    if options.inventory:
        return
    rows, rejections = [], []
    with patch.object(arkit_remote, 'SOURCE', SOURCE), ThreadPoolExecutor(max_workers=options.workers) as pool:
        for start in range(0, len(sites), options.workers):
            for result in pool.map(prepare_site, sites[start:start + options.workers]):
                rejections.extend(result['rejected'])
                row = result['row']
                if row is None:
                    continue
                if prior_rgb & set(row['rgb_sha256']):
                    rejections.append([row['site_group'], row['room'], 'Repeated historical source RGB'])
                    continue
                rows.append(row)
                prior_rgb.update(row['rgb_sha256'])
            if len(rows) >= COUNT:
                break
    if len(rows) < COUNT:
        raise ValueError(f'Expected {COUNT} sites, prepared {len(rows)}')
    rows = rows[:COUNT]
    if len({row['site_group'] for row in rows}) != COUNT:
        raise ValueError('Site group repeated')
    for row in rows:
        for role, key in (('model', 'input_file_sha256'), ('reference', 'reference_file_sha256')):
            path = PREP / DATASET / role / (row['slug'] + '.npz')
            if sha(path) != row[key]:
                raise ValueError(f'Packet changed {path}')
    selector_paths = [Path(__file__).resolve(), Path(arkit_remote.__file__).resolve(), Path(arkit.__file__).resolve(),
                      Path(prior_panel.__file__).resolve(), PUBLIC / DATASET / 'candidate_inventory.json']
    release = dict(dataset=DATASET, packets=(PREP / DATASET).as_posix(), windows=rows, gt_protocol=PROTOCOL,
                   original_source='https://github.com/apple-aiml-research/ARKitScenes',
                   selectors={p.as_posix(): sha(p) for p in selector_paths}, eligibility=audit,
                   selection_rule='Ascending eligible publisher visits and videos, one per grouped physical site, '
                                  'first 5-view window passing the existing timestamp and pose criteria and '
                                  'minimum 1000 valid reference samples per view; selected before any model runs.',
                   rejections=rejections)
    target = PUBLIC / f'{DATASET}_release.json'
    seal(target, release)
    print('Sealed', target, sha(target), flush=True)


if __name__ == '__main__':
    main()



