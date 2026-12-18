import base64, time, os, uuid
from pathlib import Path
from urllib.parse import quote
from supabase import create_client
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional
import nii, volume, analysis

app = FastAPI(title="Spinal Cord Oxygen Transport Simulator", version="0.2")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"], allow_methods=["*"], allow_headers=["*"])

class Stroke(BaseModel):
    x: float; y: float                       # mm, origin = cord centroid
    r: float = Field(1.0, gt=0.05, le=6)     # brush radius (mm) -> Gaussian sigma = r/2
    depth: float = Field(0.6, ge=0, le=0.99) # local perfusion reduction at stroke centre

def b64(a): return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()

# ---------------- Your own MRI: upload -> centerline -> cross-section -> perfusion source -> PDE ----------------
MAX_UPLOAD = 300 * 2**20

def S(sid):
    if sid not in volume.SESS: raise HTTPException(404, "session expired, upload the volume again")
    return volume.SESS[sid]

@app.post("/api/vol")
async def upload_volume(request: Request, kind: str, name: str = "", session: str = ""):
    if kind not in ("t2w", "mask", "perf"): raise HTTPException(400, "kind must be t2w, mask or perf")
    body = await request.body()
    if len(body) > MAX_UPLOAD: raise HTTPException(413, f"file larger than {MAX_UPLOAD//2**20} MB")
    try: vol, A = nii.read(body)
    except Exception as e: raise HTTPException(400, f"Cannot read {name or 'file'} as NIfTI (.nii/.nii.gz): {e}")
    sid, s = volume.session(session or None)
    s[kind] = (vol, A)
    if kind == "mask": s.pop("C", None)
    if kind == "t2w": s.pop("C", None); s.pop("sec", None)
    return dict(session=sid, kind=kind, shape=vol.shape, voxel_mm=[round(float(np.linalg.norm(A[:3, i])), 3) for i in range(3)],
                has=[k for k in ("t2w", "mask", "perf") if k in s])

def _centerline(s):
    if "C" not in s:
        if "mask" not in s: return None
        s["C"] = volume.centerline_from_mask(s["mask"][0], s["mask"][1])
    return s["C"]

class SagReq(BaseModel): session: str
class CLReq(BaseModel):
    session: str; points: list[list[float]]     # [[y_mm, z_mm], ...] clicked on the sagittal image

@app.post("/api/sagittal")
def sagittal(req: SagReq):
    s = S(req.session)
    if "t2w" not in s: raise HTTPException(400, "upload a T2w volume first")
    try: C = _centerline(s)
    except ValueError as e: raise HTTPException(400, str(e))
    t2, A = s["t2w"]
    x0 = float(C[:, 0].mean()) if C is not None else float(volume.world(A, np.array(t2.shape, float)[None]/2)[0, 0])
    img, y0, ztop, step = volume.sagittal(t2, A, x0); s["x0"] = x0
    return dict(shape=img.shape, y0=y0, ztop=ztop, step=step, img=b64(img), has_mask="mask" in s, has_perf="perf" in s,
                line=None if C is None else C[:, 1:].tolist(), length=None if C is None else len(C) - 1)

@app.post("/api/centerline")
def centerline(req: CLReq):
    s = S(req.session)
    P = sorted(([s.get("x0", 0.0), y, z] for y, z in req.points), key=lambda p: p[2])
    try: s["C"] = volume.centerline_from_points(P)
    except ValueError as e: raise HTTPException(400, str(e))
    return dict(line=s["C"][:, 1:].tolist(), length=len(s["C"]) - 1)

class ExtractReq(BaseModel):
    session: str; pos: float; h: float = Field(0.1, ge=0.05, le=0.2); tol: float = Field(0.18, gt=0.02, lt=0.6)

@app.post("/api/extract")
def extract_section(req: ExtractReq):
    s = S(req.session)
    try:
        C = _centerline(s)
        if C is None: raise ValueError("click at least 2 points along the cord on the sagittal image first")
        sec = volume.extract(C, req.pos, s["t2w"][0], s["t2w"][1], s["mask"][0] if "mask" in s else None, req.h, req.tol)
    except ValueError as e: raise HTTPException(400, str(e))
    s["sec"] = sec
    return dict(shape=sec["mask"].shape, h=sec["h"], u0=sec["u0"], v0=sec["v0"], area_mm2=sec["area"], tilt_deg=sec["tilt"],
                method=sec["method"], mask=b64(sec["mask"].astype(np.float32)), t2=b64(sec["t2"]))

class CustomReq(BaseModel):
    session: str; preset: Optional[str] = None; source: str = "paint"      # paint | preset | map
    strokes: list[Stroke] = []; mean_scale: float = Field(1.0, gt=0.1, le=3); pcrit: float = Field(10.0, gt=0.5, lt=30)
    uncertainty: Optional[float] = Field(None, gt=0, le=0.6)   # None = paper ranges; else +-fraction around baseline

@app.post("/api/solve_custom")
def solve_custom(req: CustomReq):
    s = S(req.session); sec = s.get("sec")
    if sec is None: raise HTTPException(400, "extract a cross-section first")
    t0 = time.perf_counter(); m = sec["mask"]
    try:
        if req.source == "map":
            if "perf" not in s: raise ValueError("upload a perfusion map first")
            q0 = volume.perfusion_q(sec, s["perf"][0], s["perf"][1])
        elif req.source == "preset" and req.preset in ("B", "C", "D", "E"): q0 = analysis.preset(req.preset, sec["U"], sec["V"], m)
        else: q0 = np.ones(m.shape)
    except ValueError as e: raise HTTPException(400, str(e))
    r = analysis.run(sec, q0, [x.model_dump() for x in req.strokes], req.mean_scale, req.pcrit, {}, req.uncertainty)
    r["p"] = b64(r["p"]); r["q"] = b64(r["q"]); r["shape"] = m.shape; r["ms"] = round((time.perf_counter()-t0)*1000, 1)
    return r


@app.get("/api/health")
def health(): return {"ok": True}
class UploadUrlReq(BaseModel):
    kind: str
    name: str = ""

class StorageVolReq(BaseModel):
    kind: str
    path: str
    name: str = ""
    session: str = ""

def get_storage():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise HTTPException(500, "Supabase environment variables missing")
    return create_client(url, key), url.rstrip("/")

@app.post("/api/upload-url")
def upload_url(req: UploadUrlReq):
    if req.kind not in ("t2w", "mask", "perf"):
        raise HTTPException(400, "Invalid file kind")

    client, url = get_storage()
    filename = Path(req.name).name or "volume.nii"
    path = f"uploads/{req.kind}/{uuid.uuid4().hex}_{filename}"

    try:
        signed = client.storage.from_("mri-files").create_signed_upload_url(path)
        token = signed["token"]
    except Exception as e:
        raise HTTPException(502, f"Could not create upload URL: {e}")

    signed_url = (
        f"{url}/storage/v1/object/upload/sign/"
        f"mri-files/{quote(path, safe='/')}?token={quote(token)}"
    )
    return {"path": path, "url": signed_url}

@app.post("/api/vol-storage")
def upload_volume_from_storage(req: StorageVolReq):
    if req.kind not in ("t2w", "mask", "perf"):
        raise HTTPException(400, "Invalid file kind")

    if not req.path.startswith(f"uploads/{req.kind}/"):
        raise HTTPException(400, "Invalid storage path")

    client, _ = get_storage()

    try:
        body = client.storage.from_("mri-files").download(req.path)
        vol, A = nii.read(body)
    except Exception as e:
        raise HTTPException(400, f"Could not read stored NIfTI file: {e}")

    sid, s = volume.session(req.session or None)
    s[req.kind] = (vol, A)

    if req.kind == "mask":
        s.pop("C", None)
    if req.kind == "t2w":
        s.pop("C", None)
        s.pop("sec", None)

    return dict(
        session=sid,
        kind=req.kind,
        shape=vol.shape,
        voxel_mm=[
            round(float(np.linalg.norm(A[:3, i])), 3)
            for i in range(3)
        ],
        has=[k for k in ("t2w", "mask", "perf") if k in s]
    )
app.mount("/", StaticFiles(directory=Path(__file__).parent/"static", html=True), name="static")
