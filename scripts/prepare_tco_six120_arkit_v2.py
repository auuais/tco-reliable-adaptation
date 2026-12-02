"""Replace opening ARKitScenes captures using an image-only mid-capture rule."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import io
from pathlib import Path
from unittest.mock import patch

import prepare_tco_six120_four as v1
import cv2
import numpy as np
from PIL import Image


FRACTIONS = (.50, .60, .40, .70, .30, .80, .20)
ENDPOINT_RANGE_M = (.12, .75)
MIN_ADJACENT_M = .01
MARKER_FRACTION = .045
MIN_INLIERS = 10
ROOT = v1.PREP / 'arkitscenes_v2'
PACKET_ROOT = ROOT / 'packets'
V1_RELEASE = v1.PUBLIC / 'arkitscenes_release.json'
RELEASE = v1.PUBLIC / 'arkitscenes_v2_release.json'
STAGING = ROOT / 'receipts'
# Fractions in the fixed v1 model raster bracket the calibration paper, rather than nearby room surfaces.
REFERENCE_CROPS = {422012: (.17, .16, .77, .86), 422015: (.20, .07, .78, .94), 423448: (.12, .12, .86, .80)}


def image_array(chw):
    return np.rint(chw.transpose(1, 2, 0) * 255).astype(np.uint8)


def features(detector, rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return detector.detectAndCompute(gray, None)


def image_template(rows):
    old = {row['site_group']: row for row in rows}
    detector = cv2.SIFT_create(nfeatures=1400)
    templates, source_hashes = [], {}
    for site, roi in REFERENCE_CROPS.items():
        source = v1.PREP / v1.DATASET / 'model' / (old[site]['slug'] + '.npz')
        if v1.sha(source) != old[site]['input_file_sha256']:
            raise ValueError(f'Pinned marker template frame changed for site {site}')
        with np.load(source, allow_pickle=False) as staged:
            rgb = image_array(staged['images'][2])
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = np.rint(np.array(roi) * [w, h, w, h]).astype(int)
        crop = rgb[y0:y1, x0:x1]
        points, descriptor = features(detector, crop)
        templates.append((crop.shape[:2], points, descriptor))
        source_hashes[str(site)] = old[site]['input_file_sha256']
    return templates, source_hashes


def contains_marker(color, detector, templates):
    keypoints, descriptors = features(detector, image_array(color))
    if descriptors is None:
        return False
    rgb_h, rgb_w = color.shape[1:]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for (h, w), source_points, source_descriptor in templates:
        pairs = matcher.knnMatch(source_descriptor, descriptors, k=2)
        good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .73 * b.distance]
        if len(good) < MIN_INLIERS:
            continue
        p = np.float32([source_points[x.queryIdx].pt for x in good])
        q = np.float32([keypoints[x.trainIdx].pt for x in good])
        homography, inliers = cv2.findHomography(p, q, cv2.RANSAC, 3.)
        if homography is None or int(inliers.sum()) < MIN_INLIERS:
            continue
        # Count a large matched poster only. The image boundary clips partial appearances.
        source_box = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
        box = cv2.perspectiveTransform(source_box, homography)[0]
        if not np.isfinite(box).all() or not cv2.isContourConvex(box):
            continue
        image_box = np.float32([[0, 0], [rgb_w - 1, 0], [rgb_w - 1, rgb_h - 1], [0, rgb_h - 1]])
        area, _ = cv2.intersectConvexConvex(box, image_box)
        if area / (rgb_h * rgb_w) >= MARKER_FRACTION:
            return True
    return False


def rank_windows(associated, poses, previous_frames):
    times = sorted(associated)
    previous = set(previous_frames)
    centers = np.stack([v1.centre(poses[associated[t][1]][:3]) for t in times])
    gap = np.diff(times)
    candidates = []
    for stride in (1, 2, 4, 8, 12, 16):
        starts = np.arange(len(times) - 4 * stride)
        if not len(starts):
            continue
        indices = starts[:, None] + np.arange(5) * stride
        trajectory = centers[indices]
        ends = np.linalg.norm(trajectory[:, -1] - trajectory[:, 0], axis=-1)
        adjacent = np.linalg.norm(np.diff(trajectory, axis=1), axis=-1).min(axis=1)
        mask = (ends >= ENDPOINT_RANGE_M[0]) & (ends <= ENDPOINT_RANGE_M[1]) & (adjacent > MIN_ADJACENT_M)
        for idx in indices[mask]:
            frames = tuple(times[i] for i in idx)
            if max(gap[idx[0]:idx[-1]]) <= 350 and not previous.intersection(frames):
                candidates.append((frames, stride))
    chosen = set()
    span = times[-1] - times[0]
    for fraction in FRACTIONS:
        target = times[0] + span * fraction
        ranked = sorted(candidates, key=lambda x: (abs(x[0][2] - target), x[1], x[0]))
        for frames, stride in ranked:
            if frames not in chosen and abs(frames[2] - target) <= .05 * span:
                chosen.add(frames)
                yield fraction, float((frames[2] - times[0]) / span), list(frames), stride
                break


def scene_inputs(prior, templates, exclude):
    visit = prior['source_context']['visit']
    video = prior['source_context']['video']
    trajectory = v1.arkit_remote.trajectory(video).read_bytes()
    if v1.digested(trajectory) != prior['source_context']['trajectory_sha256']:
        raise ValueError(f'Publisher trajectory changed for {video}')
    poses, rotation_error = v1.arkit.parse_trajectory(trajectory.decode())
    with ExitStack() as stack:
        data, descriptors = zip(*(stack.enter_context(v1.arkit_remote.archive(video, key, prior['source_context']['archives'][key]))
                                  for key in v1.arkit_remote.ARCHIVES))
        photos, calibrations, depths = data
        rgb = v1.arkit.frame_members(photos, video, 'png')
        calibration = v1.arkit.frame_members(calibrations, video, 'pincam')
        depth = v1.arkit.frame_members(depths, video, 'png')
        associated = v1.arkit.associations(rgb, depth, calibration, poses)
        detector = cv2.SIFT_create(nfeatures=1400)
        rejected = []
        for target, actual, times, stride in rank_windows(associated, poses, prior['frames']):
            if times[0] in exclude:
                rejected.append(dict(frames=times, reason='independent blinded paper-marker review'))
                continue
            colors, hashes, native_matrices, scaled_matrices, sizes = [], [], [], [], []
            for t in times:
                calibration_time, pose_time = associated[t]
                img = photos.read(rgb[t])
                cal = calibrations.read(calibration[calibration_time])
                w, h, fx, fy, cx, cy = np.fromstring(cal.decode(), sep=' ')
                native = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
                with Image.open(io.BytesIO(img)) as im:
                    if im.size != (w, h) or im.mode != 'RGB':
                        raise ValueError(f'Invalid source shape for {video} frame {t}')
                    color, intr = v1.resize_geometry(im, native)
                colors.append(color)
                hashes.append(dict(rgb=v1.digested(img), calibration=v1.digested(cal), timestamp_ms=t,
                                   intrinsic_ms=calibration_time, pose_ms=pose_time))
                native_matrices.append(native)
                scaled_matrices.append(intr)
                sizes.append((w, h))
            if any(contains_marker(c, detector, templates) for c in colors):
                rejected.append(dict(frames=times, reason='large calibration poster in RGB'))
                continue
            arrays = []
            for t, color, hashes_row, native, intr, size in zip(times, colors, hashes, native_matrices, scaled_matrices, sizes):
                payload = depths.read(depth[t])
                with Image.open(io.BytesIO(payload)) as dep:
                    if dep.size != size:
                        raise ValueError(f'Invalid synchronized RGB-D shape for {video} frame {t}')
                    mm = np.asarray(dep)
                pose = poses[hashes_row['pose_ms']]
                points, mask, error = v1.dense_reference(mm, native, intr, color.shape[-2:][::-1], np.linalg.inv(pose))
                hashes_row.update(depth=v1.digested(payload), max_correspondence_px=error)
                arrays.append((color, pose[:3], intr, points, mask))
            if min(int(frame[-1].sum()) for frame in arrays) < v1.MIN_PIXELS:
                rejected.append(dict(frames=times, reason='insufficient measured geometry'))
                continue
            row = v1.packet(v1.DATASET, prior['site_group'], prior['trajectory'], times, hashes, arrays,
                            dict(visit=visit, video=video, split=v1.arkit_remote.SPLIT,
                                 publisher_revision=v1.arkit.REVISION, trajectory_sha256=v1.digested(trajectory),
                                 archives=dict(zip(v1.arkit_remote.ARCHIVES, descriptors)), stride=stride,
                                 desired_mid_capture_fraction=target, actual_mid_capture_fraction=actual,
                                 original_frames=prior['frames'], rejected=rejected,
                                 pose_rotation_check_max_error=rotation_error))
            print('Prepared ARKit v2', row['site_group'], target, round(actual, 3), times, flush=True)
            return row
    raise ValueError(f'No mid-capture window passed the pinned checks for visit {visit}: {rejected}')


def candidate(prior, templates, exclude):
    marked = exclude.get(str(prior['site_group']), [])
    name = f"{prior['site_group']}__" + ('auto' if not marked else '-'.join(map(str, sorted(marked))))
    path = STAGING / (name + '.json')
    if path.exists():
        record = v1.read(path)
        if record['selector_sha256'] != v1.sha(__file__):
            raise ValueError(f'Site receipt selector changed {path}')
        return record['row']
    row = scene_inputs(prior, templates, marked)
    v1.seal(path, dict(row=row, selector_sha256=v1.sha(__file__)))
    return row


def contact(rows):
    from PIL import ImageDraw

    size = (140, 105)
    canvas = Image.new('RGB', (135 + 5 * 143, len(rows) * 107), 'white')
    pen = ImageDraw.Draw(canvas)
    for r, row in enumerate(rows):
        pen.text((0, r * 107 + 22), f"{row['site_group']} / {row['frames'][0]}", fill='black')
        path = PACKET_ROOT / v1.DATASET / 'model' / (row['slug'] + '.npz')
        with np.load(path, allow_pickle=False) as prepared:
            for i, color in enumerate(prepared['images']):
                im = Image.fromarray(image_array(color)).resize(size, Image.Resampling.BILINEAR)
                canvas.paste(im, (135 + i * 143, r * 107))
    path = ROOT / 'mid_capture_review.jpg'
    canvas.save(path, quality=88)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    prior = v1.read(V1_RELEASE)
    excluded = {} if args.review is None else v1.read(args.review)['paper_target_rejections']
    templates, template_hashes = image_template(prior['windows'])
    with (patch.object(v1, 'PREP', PACKET_ROOT), patch.object(v1.arkit_remote, 'SOURCE', v1.SOURCE),
          ThreadPoolExecutor(max_workers=args.workers) as pool):
        rows = list(pool.map(lambda row: candidate(row, templates, excluded), prior['windows']))
    all_hashes = [h for row in rows for h in row['rgb_sha256']]
    prior_hashes = {h for row in prior['windows'] for h in row['rgb_sha256']}
    if len(set(all_hashes)) != 100 or prior_hashes.intersection(all_hashes):
        raise ValueError('Source RGB repeated')
    for row in rows:
        for role, field in [('model', 'input_file_sha256'), ('reference', 'reference_file_sha256')]:
            path = PACKET_ROOT / v1.DATASET / role / (row['slug'] + '.npz')
            if v1.sha(path) != row[field]:
                raise ValueError(f'Release packet changed {path}')
    sheet = contact(rows)
    if args.review is None:
        print('Ready for blinded RGB-only review', sheet, v1.sha(sheet), flush=True)
        return
    review = v1.read(args.review)
    if v1.sha(sheet) != review.get('approved_contact_sha256'):
        print('Review revised blinded sheet before sealing', sheet, v1.sha(sheet), flush=True)
        return
    selector_paths = [Path(__file__).resolve(), args.review.resolve(), Path(v1.__file__).resolve(), V1_RELEASE.resolve()]
    release = dict(dataset=v1.DATASET, packets=(PACKET_ROOT / v1.DATASET).as_posix(), windows=rows,
                   gt_protocol=v1.PROTOCOL, original_source=prior['original_source'],
                   selectors={p.as_posix(): v1.sha(p) for p in selector_paths},
                   original_release_sha256=v1.sha(V1_RELEASE), marker_template_input_sha256=template_hashes,
                   selection_rule='Same frozen site groups and videos. Try the ordered mid-capture target fractions, '
                                  'pose-eligible windows with 0.12–0.75 m end-to-end travel, >1 cm consecutive '
                                  'baselines and no original frames. Image-only screen for the repeated paper '
                                  'calibration target. Verify the synchronized measured geometry and RGB contact '
                                  'sheet before release, blind to model outputs.',
                   target_fractions=list(FRACTIONS), image_marker_minimum_inliers=MIN_INLIERS,
                   image_marker_match_area_fraction=MARKER_FRACTION, review=review)
    v1.seal(RELEASE, release)
    print('Sealed', RELEASE, v1.sha(RELEASE), flush=True)


if __name__ == '__main__':
    main()
