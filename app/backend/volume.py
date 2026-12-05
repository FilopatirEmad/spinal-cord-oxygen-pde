"""MRI volume -> centerline -> perpendicular cord cross-section (mask, U, V in mm, origin at cord centroid)."""
import uuid
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import savgol_filter

SESS = {}

def session(sid=None):
    if sid and sid in SESS: return sid, SESS[sid]
    sid = uuid.uuid4().hex[:12]; SESS[sid] = {}
    if len(SESS) > 20: SESS.pop(next(iter(SESS)))
    return sid, SESS[sid]

def world(A, ijk): return ijk @ A[:3, :3].T + A[:3, 3]

def sample(vol, A, pts, order=1):
    inv = np.linalg.inv(A); ijk = (pts - A[:3, 3]) @ inv[:3, :3].T
    return ndi.map_coordinates(vol, ijk.reshape(-1, 3).T, order=order, mode='constant', cval=0.0).reshape(pts.shape[:-1])

def _smooth(C, win=25):
    n = len(C); w = min(win, n - (1 - n % 2))
    if w >= 7: C = savgol_filter(C, w, 3, axis=0, mode='interp')
    return C

def centerline_from_mask(mask, A):
    W = world(A, np.argwhere(mask > 0.5).astype(float))
    if len(W) < 200: raise ValueError("mask is empty or too small")
    c = W.mean(0); ax = np.linalg.svd(W - c, full_matrices=False)[2][0]
    if ax[2] < 0: ax = -ax
    t = (W - c) @ ax; bins = np.floor(t - t.min()).astype(int); out = []
    for b in range(bins.max() + 1):
        s = W[bins == b]
        if len(s) >= 5: out.append(s.mean(0))
    if len(out) < 8: raise ValueError("mask too short along its main axis")
    return _smooth(np.array(out))

def centerline_from_points(P):
    P = np.asarray(P, float)
    if len(P) < 2: raise ValueError("need at least 2 points")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    g = np.arange(0, s[-1], 1.0)
    return _smooth(np.stack([np.interp(g, s, P[:, i]) for i in range(3)], 1), 15)

def tangents(C):
    T = np.gradient(C, axis=0); return T / np.linalg.norm(T, axis=1, keepdims=True)

def basis(t):
    e1 = np.array([1., 0, 0]); e1 = e1 - (e1 @ t) * t; e1 /= np.linalg.norm(e1)
    e2 = np.cross(t, e1)
    return (e1, -e2) if e2[1] < 0 else (e1, e2)      # e1 = left-right, e2 = anterior (ventral)

def sagittal(t2, A, x0, step=0.5):
    corners = world(A, np.array([[i, j, k] for i in (0, t2.shape[0]) for j in (0, t2.shape[1]) for k in (0, t2.shape[2])], float))
    (_, y0, z0), (_, y1, z1) = corners.min(0), corners.max(0)
    ys = np.arange(y0, y1, step); zs = np.arange(z1, z0, -step)
    Y, Z = np.meshgrid(ys, zs)
    pts = np.stack([np.full_like(Y, x0), Y, Z], -1)
    return sample(t2, A, pts), float(y0), float(z1), step

def _largest_at_centre(m, r_mm, h):
    lab, n = ndi.label(m)
    if n == 0: return None
    cy, cx = m.shape[0] // 2, m.shape[1] // 2
    yy, xx = np.ogrid[:m.shape[0], :m.shape[1]]; near = (yy-cy)**2 + (xx-cx)**2 <= (r_mm/h)**2
    ids = lab[near & m]; ids = ids[ids > 0]
    k = np.bincount(ids).argmax() if len(ids) else np.bincount(lab[lab > 0]).argmax()
    return ndi.binary_fill_holes(lab == k)

def extract(C, pos_mm, t2, A, mask=None, h=0.1, tol=0.18, half=12.0):
    i = int(np.clip(round(pos_mm), 1, len(C) - 2)); t = tangents(C)[i]; e1, e2 = basis(t)
    g = np.arange(-half, half + h / 2, h); U, V = np.meshgrid(g, g)
    pts = C[i] + U[..., None] * e1 + V[..., None] * e2
    img = sample(t2, A, pts)
    if mask is not None:
        m = _largest_at_centre(sample(mask, A, pts) > 0.5, 2.5, h); method = "supplied mask"
    else:
        lo, hi = np.percentile(img, [1, 99]); d2 = U**2 + V**2
        med = np.median(img[d2 <= 1.0]); cand = (np.abs(img - med) <= tol * (hi - lo)) & (d2 <= 9.0**2)
        cand = ndi.binary_opening(cand, iterations=max(1, int(round(0.4 / h))))
        m = _largest_at_centre(cand, 1.5, h); method = "seeded region growing (approximate)"
    if m is None or m.sum() * h * h < 5: raise ValueError("no cord found at this position. Try another level, or adjust tolerance")
    if m.sum() * h * h > 250: raise ValueError("region leaked outside the cord (area > 250 mm²). Lower the tolerance or supply a mask")
    yy, xx = np.nonzero(m); cy, cx = yy.mean(), xx.mean(); pad = int(round(2.5 / h))
    r0, r1 = max(yy.min() - pad, 0), min(yy.max() + pad + 1, m.shape[0]); c0, c1 = max(xx.min() - pad, 0), min(xx.max() + pad + 1, m.shape[1])
    u0 = (c0 - cx) * h; v0 = (r0 - cy) * h
    gu = u0 + np.arange(c1 - c0) * h; gv = v0 + np.arange(r1 - r0) * h
    Uc, Vc = np.meshgrid(gu, gv)
    ctr = C[i] + (cx - m.shape[1] // 2) * h * e1 + (cy - m.shape[0] // 2) * h * e2
    return dict(mask=m[r0:r1, c0:c1], U=Uc, V=Vc, t2=img[r0:r1, c0:c1].astype(np.float32), h=h, u0=float(u0), v0=float(v0),
                area=float(m.sum() * h * h), tilt=float(np.degrees(np.arccos(abs(t[2])))), method=method,
                e1=e1, e2=e2, centre=ctr, pos=i)

def perfusion_q(sec, perf, PA):
    pts = sec['centre'] + sec['U'][..., None] * sec['e1'] + sec['V'][..., None] * sec['e2']
    f = sample(perf, PA, pts); m = sec['mask']; f = np.where(np.isfinite(f), f, 0)
    if f[m].mean() <= 0 or (f[m] > 0).mean() < 0.5: raise ValueError("perfusion map has no signal inside the cord at this level (check that it shares the T2w space)")
    return np.maximum(f / f[m].mean(), 0.0)
