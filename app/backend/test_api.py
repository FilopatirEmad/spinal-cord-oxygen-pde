"""HTTP round trip: upload synthetic T2w + mask -> sagittal -> extract -> solve."""
from fastapi.testclient import TestClient
from main import app
from test_pipeline import write_nii, vol as _v, A as _A, mask as _m
c = TestClient(app)
assert c.get("/api/health").json()["ok"]
assert c.get("/").status_code == 200 and "Upload your scan" in c.get("/").text
sid = c.post("/api/vol?kind=t2w&name=t.nii.gz", content=write_nii(_v, _A)).json()["session"]
c.post(f"/api/vol?kind=mask&name=m.nii.gz&session={sid}", content=write_nii(_m, _A))
sag = c.post("/api/sagittal", json=dict(session=sid)).json(); assert sag["length"] > 50
ex = c.post("/api/extract", json=dict(session=sid, pos=60, h=0.2)).json(); assert 35 < ex["area_mm2"] < 55
r = c.post("/api/solve_custom", json=dict(session=sid, source="preset", preset="C", uncertainty=0.1)).json()
assert r["solver"]["converged"] and r["range"]["low"]["H"] <= r["H_pcrit"] <= r["range"]["high"]["H"]
u = c.post("/api/solve_custom", json=dict(session=sid, source="paint")).json()
assert abs(u["pmean"] - 26.005) < 0.01 and u["H"]["H10"] == 0
print("API round trip OK")
