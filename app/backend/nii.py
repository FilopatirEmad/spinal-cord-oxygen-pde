"""Minimal NIfTI-1 reader (.nii / .nii.gz). No nibabel needed. Returns (volume, affine voxel->world mm, RAS+)."""
import gzip
import numpy as np

_DT = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4'}

def read(data: bytes):
    if data[:2] == b'\x1f\x8b':
        data = gzip.decompress(data)
    if len(data) < 352:
        raise ValueError("file too small")
    e = '<' if int.from_bytes(data[:4], 'little') == 348 else '>'
    if int.from_bytes(data[:4], 'little' if e == '<' else 'big') != 348:
        raise ValueError("not a NIfTI-1 file")
    g = lambda dt, n, off: np.frombuffer(data, e + dt, n, off)
    dim = g('i2', 8, 40); nd = int(dim[0]); shape = tuple(int(x) for x in dim[1:1 + nd])
    code = int(g('i2', 1, 70)[0])
    if code not in _DT: raise ValueError(f"unsupported datatype {code}")
    pix = g('f4', 8, 76).astype(float); off = int(g('f4', 1, 108)[0])
    slope, inter = (float(g('f4', 1, 112)[0]), float(g('f4', 1, 116)[0]))
    n = int(np.prod(shape))
    vol = np.frombuffer(data, e + _DT[code], n, off).reshape(shape, order='F').astype(np.float32)
    if slope not in (0.0,) and not np.isnan(slope): vol = vol * slope + inter
    if nd > 3: vol = vol[(slice(None),) * 3 + (0,) * (nd - 3)]   # 4-D: first volume
    qc, sc = int(g('i2', 1, 252)[0]), int(g('i2', 1, 254)[0])
    A = np.eye(4)
    if sc > 0:
        A[:3, :] = np.vstack([g('f4', 4, 280), g('f4', 4, 296), g('f4', 4, 312)]).astype(float)
    elif qc > 0:
        b, c, d = g('f4', 3, 256).astype(float); a = np.sqrt(max(0.0, 1 - b*b - c*c - d*d))
        R = np.array([[a*a+b*b-c*c-d*d, 2*b*c-2*a*d, 2*b*d+2*a*c],
                      [2*b*c+2*a*d, a*a+c*c-b*b-d*d, 2*c*d-2*a*b],
                      [2*b*d-2*a*c, 2*c*d+2*a*b, a*a+d*d-c*c-b*b]])
        qf = -1.0 if pix[0] < 0 else 1.0
        A[:3, :3] = R @ np.diag([pix[1], pix[2], pix[3] * qf]); A[:3, 3] = g('f4', 3, 268)
    else:
        A[:3, :3] = np.diag(pix[1:4])
    return vol, A
