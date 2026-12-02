"""Independently check driving pose directions, held masks and two raw-source reprojections."""

from itertools import combinations
from pathlib import Path
import os
import zipfile

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from prepare_tco_final_ln_data import array_signature
from tco_final_ln_protocol import ROOT, read, seal, sha


PUBLIC = ROOT / 'results/tco_six120_v1'
DATA = Path('E:/ResearchData/TCO')
ASSETS = DATA / 'preparation/tco_six120_v1'


def file_arrays(release, row):
    base = Path(release['packets'])
    results = []
    for role, field in (('model', 'input_file_sha256'), ('reference', 'reference_file_sha256')):
        path = base / role / (row['slug'] + '.npz')
        assert sha(path) == row[field]
        with np.load(path, allow_pickle=False) as npz:
            results.append(dict(npz))
    model, truth = results
    assert array_signature(dict(rgb=model['images'], poses=model['extrs'], intrinsics=model['intrs'])) == row['input_sha256']
    assert array_signature(dict(surface=truth['pointclouds'],mask=truth['valid_mask'])) == row['reference_sha256']
    return model, truth


def geometry(release):
    errors, depth_errors, support = [], [], []
    for row in release['windows']:
        model, truth = file_arrays(release, row)
        mask, depth = truth['valid_mask'], truth['depth']
        assert np.array_equal(mask, depth > 0) and np.all(truth['pointclouds'][~mask] == 0)
        assert np.allclose(np.linalg.det(model['extrs'][:, :, :3]), 1, atol=2e-5)
        for i in range(5):
            R, t = model['extrs'][i,:,:3], model['extrs'][i,:,3]
            valid = mask[i]
            camera = truth['pointclouds'][i,valid].astype(float) @ R.T + t
            uvw = camera @ model['intrs'][i].astype(float).T
            xy = np.column_stack(np.nonzero(valid))[:, ::-1]
            errors.append(float(np.abs(uvw[:, :2] / uvw[:, 2:] - xy).max()))
            depth_errors.append(float(np.abs(camera[:, 2] - depth[i,valid]).max()))
            support.append(int(valid.sum()))
    assert max(errors) < .501 and max(depth_errors) < 1e-4
    return dict(reference_support=[min(support), max(support)], max_roundtrip_px=max(errors),
                max_roundtrip_depth_m=max(depth_errors))


def z_coverage(camera, proj, shape, max_depth):
    h, w = shape
    good = np.isfinite(camera).all(axis=1) & (camera[:, 2] >= .5) & (camera[:, 2] <= max_depth)
    pixels = proj[good]
    x, y = np.rint(pixels[:,:2] / pixels[:,2:]).astype(int).T
    depth = camera[good,2]
    visible = (x>=0)&(x<w)&(y>=0)&(y<h)
    nearest = np.full(h*w, np.inf)
    np.minimum.at(nearest, (y*w+x)[visible], depth[visible])
    nearest[~np.isfinite(nearest)] = 0
    return nearest.reshape(h,w)


def matrix(R, t):
    result = np.eye(4)
    result[:3,:3],result[:3,3] = R,t
    return result


def parse(payload):
    values = {}
    for line in payload.decode().splitlines():
        key, _, value = line.partition(':')
        if key.startswith(('R','T','P','S')):
            values[key] = np.fromstring(value, sep=' ')
    return values


def kitti_source(release):
    row = min(release['windows'], key=lambda x: x['slug'])
    model, reference = file_arrays(release, row)
    date = row['room'][:10]
    cache = DATA / 'data/kitti_raw'
    calib = cache / (date + '_calib.zip')
    assert sha(calib) == row['calibration_sha256']
    with zipfile.ZipFile(calib) as z:
        c = parse(z.read(date+'/calib_cam_to_cam.txt'))
        v = parse(z.read(date+'/calib_velo_to_cam.txt'))
        o = parse(z.read(date+'/calib_imu_to_velo.txt'))
    forwards = c['P_rect_02'].reshape(3,4)
    optical = forwards[:,:3]
    rect = matrix(c['R_rect_00'].reshape(3,3),[0,0,0])
    laser = matrix(v['R'].reshape(3,3),v['T'])
    imu = matrix(o['R'].reshape(3,3),o['T'])
    baseline = matrix(np.eye(3),np.linalg.solve(optical,forwards[:,3]))
    c_from_imu = baseline @ rect @ laser @ imu
    h, w = row['raster']
    sx, sy = [w,h] / c['S_rect_02']
    resize = np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    raw_pose, dev, counts = [], [], []
    for i, photo in enumerate(row['frames']):
        stem = photo.replace('/image_02/', '/velodyne_points/').replace('.png','.bin')
        raw = cache/'members'/stem
        assert sha(raw)==row['source_member_sha256'][stem]
        measured = np.fromfile(raw,dtype='<f4').reshape(-1,4)[:,:3].astype(float)
        homog = np.column_stack((measured,np.ones(len(measured))))
        native = homog @ (forwards @ rect @ laser).T
        # Use direct KITTI projection before the pixel-center affine and an independent min reduction.
        scaled = native @ resize.T
        camera = homog @ (baseline @ rect @ laser)[:3].T
        zhat = z_coverage(camera,scaled,row['raster'],100.)
        assert np.array_equal(zhat>0,reference['valid_mask'][i])
        dev.append(float(np.max(np.abs(zhat-reference['depth'][i]))))
        counts.append(int((zhat>0).sum()))
        sensor = photo.replace('/image_02/', '/oxts/').replace('.png','.txt')
        imu_path = cache/'members'/sensor
        assert sha(imu_path)==row['source_member_sha256'][sensor]
        raw_pose.append(np.loadtxt(imu_path)[:6])
    lat,lon,alt,*_ = np.array(raw_pose).T
    yaw,pitch,roll = np.array(raw_pose)[:,[5,4,3]].T
    scale = np.cos(np.radians(lat[0])) * 6378137
    xy = scale*np.column_stack((np.radians(lon),np.log(np.tan(np.pi/4+np.radians(lat)/2))))
    xyz = np.column_stack((xy,alt)); xyz-=xyz[0]
    camera_pose = [matrix(R,t) @ np.linalg.inv(c_from_imu) for R,t in zip(
        Rotation.from_euler('ZYX',np.column_stack((yaw,pitch,roll))).as_matrix(),xyz)]
    w2c = np.stack([(np.linalg.inv(T) @ camera_pose[0])[:3] for T in camera_pose])
    assert np.max(np.abs(w2c - model['extrs'])) < 1e-5 and max(dev) < 1e-5
    return dict(slug=row['slug'],max_raw_projected_depth_error_m=max(dev),raw_support_per_view=counts,
                max_source_pose_matrix_delta=float(np.max(np.abs(w2c-model['extrs']))))


def av2_source(release):
    from pyarrow.feather import read_table

    row = min(release['windows'], key=lambda x: x['slug'])
    model, reference = file_arrays(release, row)
    root = ASSETS/'av2_source'
    prefix = 'datasets/av2/sensor/val/'

    def table(meta):
        path = root / meta['key'].removeprefix(prefix)
        assert sha(path) == meta['sha256']
        return read_table(path).to_pydict()

    e = table(row['extrinsics'])
    k = table(row['reference_intrinsics_source'])
    track = table(row['trajectory'])
    name = e['sensor_name'].index(row['source_rgb_camera'])
    calibration = matrix(Rotation.from_quat([e[k][name] for k in ('qx','qy','qz','qw')]).as_matrix(),
                         [e[k][name] for k in ('tx_m','ty_m','tz_m')])
    camera_idx = k['sensor_name'].index(row['source_rgb_camera'])
    f_x, f_y, c_x, c_y, width, height = [k[key][camera_idx] for key in ('fx_px','fy_px','cx_px','cy_px','width_px','height_px')]
    intrinsic = np.array([[f_x,0,c_x],[0,f_y,c_y],[0,0,1.]])
    h,w = row['raster']
    sx,sy = w/width,h/height
    intrinsic = np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]]) @ intrinsic
    assert np.allclose(model['intrs'][0],intrinsic,atol=1e-5)
    time = np.asarray(track['timestamp_ns'], dtype=np.int64)
    query = np.asarray(row['frames']+row['lidar_frames'], dtype=np.int64)
    t = (time-time[0])*.000000001
    q = (query-time[0])*.000000001
    quat = np.column_stack([track[k] for k in ('qx','qy','qz','qw')])
    rotations = Slerp(t,Rotation.from_quat(quat))(q).as_matrix()
    translations = np.stack([np.interp(q,t,track[k]) for k in ('tx_m','ty_m','tz_m')],axis=1)
    ego = [matrix(R,p) for R,p in zip(rotations,translations)]
    cams = [T @ calibration for T in ego[:5]]
    city_from_local = matrix(np.eye(3),cams[0][:3,3])
    w2c = np.stack([(np.linalg.inv(T) @ city_from_local)[:3] for T in cams])
    assert np.max(np.abs(w2c - model['extrs'])) < 1e-5
    errors, counts = [], []
    for i, (T, sources) in enumerate(zip(ego[5:],row['source_data'])):
        sweep = table(sources['lidar'])
        xyz = np.column_stack([sweep[k] for k in ('x','y','z')])
        transform = np.linalg.inv(cams[i]) @ T
        camera = xyz @ transform[:3,:3].T + transform[:3,3]
        pixels = camera @ intrinsic.T
        zhat = z_coverage(camera,pixels,row['raster'],80.)
        changed = np.count_nonzero(np.abs(zhat-reference['depth'][i]) > 1e-5)
        assert changed <= 3
        errors.append(int(changed)); counts.append(int((zhat>0).sum()))
    return dict(slug=row['slug'],raw_support_per_view=counts,rounding_differences_per_view=errors,
                max_source_pose_matrix_delta=float(np.max(np.abs(w2c-model['extrs']))))


def separations(kitti, av2):
    sites = [np.array(row['gps_positions_latitude_longitude_altitude']) for row in kitti['windows']]
    lat0 = np.mean([pts[0,0] for pts in sites]); radius=6378137.
    latlon = [np.radians(pts[:,:2]) * radius * [1,np.cos(np.radians(lat0))] for pts in sites]
    d1 = min(float(np.linalg.norm(a[:,None]-b[None,:],axis=-1).min()) for a,b in combinations(latlon,2))
    d2 = min(float(np.linalg.norm(np.asarray(a['city_camera_centers_m'])[:,None,:2] -
                np.asarray(b['city_camera_centers_m'])[None,:,:2],axis=-1).min())
                for a,b in combinations(av2['windows'],2) if a['city']==b['city'])
    assert d1>=249 and d2>=250
    return dict(kitti_equirectangular_independent_m=d1,argoverse2_same_city_euclidean_m=d2)


def main():
    k, a = [PUBLIC / name for name in ('kitti.json','argoverse2_release.json')]
    kitti, av2 = read(k), read(a)
    out = dict(kitti=dict(release_sha256=sha(k),**geometry(kitti),**kitti_source(kitti)),
               argoverse2=dict(release_sha256=sha(a),**geometry(av2),**av2_source(av2)),
               physical_site_separation=separations(kitti,av2))
    seal(PUBLIC/'independent_driving_geometry.json',out)
    print(out)


if __name__=='__main__':
    main()
