"""Choose a supplied-camera depth scale using five-view RGB census consistency."""
import numpy as np


def _camera_matrices(extrinsics, intrinsics):
    cameras = np.asarray(extrinsics, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    if cameras.shape == (5, 3, 4):
        cameras = np.concatenate([cameras, np.broadcast_to([0., 0., 0., 1.], (5, 1, 4))], axis=1)
    if cameras.shape != (5, 4, 4) or k.shape != (5, 3, 3):
        raise ValueError('Expected five world-to-camera transforms and five 3-by-3 pixel intrinsics')
    if (not np.isfinite(cameras).all() or not np.isfinite(k).all()
            or not np.allclose(cameras[:, 3, :], [0., 0., 0., 1.])
            or not np.allclose(k[:, 2, :], [0., 0., 1.])):
        raise ValueError('Expected finite affine cameras and pixel intrinsics with homogeneous last rows')
    try:
        return cameras, np.linalg.inv(cameras), k, np.linalg.inv(k)
    except np.linalg.LinAlgError as error:
        raise ValueError('Camera transformations and intrinsics must be invertible') from error


def _sample_target(gray, source_points, relative, k, scale):
    """Project an array of (x,y,z) stencils; retain valid bilinear samples only."""
    h,w = gray.shape
    camera = scale * (source_points @ relative[:3, :3].T) + relative[:3, 3]
    homogeneous = camera @ k.T
    xy = np.full_like(homogeneous[..., :2], np.nan)
    positive = np.isfinite(camera).all(axis=-1) & (camera[..., 2] > 0)
    np.divide(homogeneous[..., :2], homogeneous[..., 2, None], out=xy, where=positive[..., None])
    x,y = np.moveaxis(xy, -1, 0)
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    x = np.where(inside, x, 0.)
    y = np.where(inside, y, 0.)
    x0,y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1,y1 = np.minimum(x0+1,w-1), np.minimum(y0+1,h-1)
    dx,dy = x-x0,y-y0
    values = (1-dy) * ((1-dx)*gray[y0,x0] + dx*gray[y0,x1]) + dy * ((1-dx)*gray[y1,x0] + dx*gray[y1,x1])
    return values, (positive & inside).all(axis=1)


def choose_scale(images, depth, extrinsics, intrinsics, final_scale, starting_scale):
    """Return a JSON-safe two-scale vote and diagnostics for all 20 ordered pairs.

    Images use CHW RGB in [0,1]; depth is the five final raw axial-depth maps.
    Positive depth multiplied by a scale has the units of the supplied camera
    translations. Integer coordinates denote pixel centers. An eligible source
    sign compared with a zero target contrast counts as a mismatch.
    """
    rgb = np.asarray(images)
    raw = np.asarray(depth)
    if rgb.ndim != 4 or rgb.shape[:2] != (5,3) or min(rgb.shape[2:]) < 1 or raw.shape != (5,*rgb.shape[2:]):
        raise ValueError('Expected five CHW RGB images and five aligned axial depth maps')
    if not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 1:
        raise ValueError('Expected finite RGB intensities in [0,1]')
    final,starting = float(final_scale),float(starting_scale)
    if not all(np.isfinite(v) and v>0 for v in (final,starting)):
        raise ValueError('Expected two finite, strictly positive metric-depth scales')
    w2c,c2w,k,inv_k = _camera_matrices(extrinsics,intrinsics)
    gray = 0.299 * rgb[:,0].astype(np.float64) + 0.587 * rgb[:,1].astype(np.float64) + 0.114 * rgb[:,2].astype(np.float64)
    h,w = raw.shape[1:]
    xx,yy = np.meshgrid(np.arange(8,w-3,16),np.arange(8,h-3,16))
    x = xx.ravel()[:,None] + np.array([0,-2,2,0,0])
    y = yy.ravel()[:,None] + np.array([0,0,0,-2,2])
    pixels = np.stack((x,y,np.ones_like(x)),axis=-1)
    pairs = []
    for source in range(5):
        rays = pixels @ inv_k[source].T
        rays /= rays[...,2,None]
        z = raw[source,y,x]
        good_z = np.isfinite(z) & (z>0)
        # A rejected source stencil can safely be projected with finite dummy depths.
        points = np.where(good_z,z,1.)[...,None] * rays
        values = gray[source,y,x]
        contrast = values[:,1:] - values[:,:1]
        signs = np.sign(contrast)
        eligible = np.abs(contrast) >= 0.02
        source_ok = good_z.all(axis=1) & (eligible.sum(axis=1)>=2)
        for target in range(5):
            if source == target:
                continue
            relative = w2c[target] @ c2w[source]
            a,ok_a = _sample_target(gray[target],points,relative,k[target],final)
            b,ok_b = _sample_target(gray[target],points,relative,k[target],starting)
            use = source_ok & ok_a & ok_b
            mask = eligible & use[:,None]
            centers,count = int(use.sum()),int(mask.sum())
            pair = dict(source=source,target=target,valid=centers>=32,grid_centers=int(len(x)),
                        eligible_source_centers=int(source_ok.sum()),common_centers=centers,eligible_signs=count,
                        final_mismatches=None,starting_mismatches=None,final_loss=None,starting_loss=None,
                        final_minus_starting=None)
            if pair['valid']:
                bad_a = int(np.count_nonzero(mask & (np.sign(a[:,1:]-a[:,:1])!=signs)))
                bad_b = int(np.count_nonzero(mask & (np.sign(b[:,1:]-b[:,:1])!=signs)))
                pair.update(final_mismatches=bad_a,starting_mismatches=bad_b,final_loss=bad_a/count,
                            starting_loss=bad_b/count,final_minus_starting=(bad_a-bad_b)/count)
            pairs.append(pair)
    usable = [p for p in pairs if p['valid']]
    views = sorted({p['source'] for p in usable})
    median = float(np.median([p['final_minus_starting'] for p in usable])) if usable else None
    votes = sum(p['final_minus_starting']>0 for p in usable)
    passed = len(usable)>=4 and len(views)>=3 and median>=0.02 and votes>len(usable)/2
    return dict(selected='starting' if passed else 'final',selected_scale=starting if passed else final,
                final_scale=final,starting_scale=starting,valid_pairs=len(usable),valid_source_views=views,
                pairs_favoring_starting=votes,median_final_minus_starting=median,pairs=pairs)
