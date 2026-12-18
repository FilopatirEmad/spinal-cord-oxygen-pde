# Perfusion is not oxygen: use your own MRI

Local web app for the Team Synapse paper (steady-state reaction-diffusion model of cord PO2).

## Run
    cd backend
    pip install -r requirements.txt
    uvicorn main:app --port 8000
    # open http://127.0.0.1:8000

## Flow
Upload T2w (+ optional cord mask, + optional perfusion map) -> centerline -> pick a level -> perfusion source
(paint / paper cases B-E / uploaded map) -> PDE -> PO2 map + plausible range of the hypoxic fraction.

## Install on mobile
When hosted over HTTPS, the web interface can be installed from a supported browser. On Android/Chrome, use the **Install app** button when it appears; on iPhone/iPad, use **Share -> Add to Home Screen** in Safari. The installed app still needs an internet connection and the running API server to upload scans and calculate results; it does not work offline.

- `nii.py` reads .nii/.nii.gz itself (no nibabel). `volume.py` builds the centerline and the perpendicular cross-section.
- No mask: click 2+ points along the cord on the sagittal view; the section is found by seeded region growing (approximate, check the red outline). A mask (e.g. from SCT) is more reliable.
- The perfusion map must be in the same scanner space as the T2w; it is resampled onto the plane and rescaled to mean 1 in the cord.
- The H range solves the PDE at the extreme corners of Vmax, pa, Km (the paper's ranges).

## Files
- `backend/solver.py` finite-difference Laplacian + damped Newton (same numerics as `code/cordpde.py`)
- `backend/patterns.py`, `analysis.py` paper cases B-E, strokes, H range
- `backend/main.py` FastAPI endpoints (`/api/vol`, `/api/sagittal`, `/api/centerline`, `/api/extract`, `/api/solve_custom`)
- `backend/static/` the interface (plain HTML/CSS/JS, local fonts)

## Tests
    pip install -r backend/requirements-dev.txt
    cd backend && python test_pipeline.py && python test_api.py

## Privacy
Uploaded volumes are kept in server memory only (last 20 sessions). Run it locally; do not host it publicly with patient data.

Research and teaching tool. Not for clinical use.
