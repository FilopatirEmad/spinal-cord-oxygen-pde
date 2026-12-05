# Spinal cord oxygen PDE – code (Team Synapse)

Steady-state 2-D reaction–diffusion model of tissue PO2 on spinal cord cross-sections,
solved by finite differences with damped Newton iteration.

## Data
Public dataset: OpenNeuro ds004507 "Spinal Cord Head Positions" (CC0), subject sub-002, session headNormal.
`loadnii.py` expects these two files (note the `_nii.gz` suffix used here; rename a downloaded `.nii.gz` file if needed):

- `sub-002_ses-headNormal_T2w_nii.gz`   (T2-weighted volume)
- `sub-002_ses-headNormal_T2w_seg-manual_nii.gz`   (manual cord segmentation)

Set the folder with the environment variable `CORD_DATA_DIR` (default `/mnt/user-data/uploads/`):

    export CORD_DATA_DIR=/path/to/folder

## Requirements
Python 3, numpy, scipy, matplotlib (see requirements.txt).

## Files and run order
| File | Purpose |
|---|---|
| `loadnii.py` | reads the NIfTI files |
| `cordpde.py` | cross-section extraction, parameters, solver, `uniform_p`, `fstar` |
| `patterns.py` | perfusion patterns (gradient, Gaussian dips) |
| `verify1.py` | calibrates the Case C widths on a disk |
| `verify2.py` | manufactured-solution test and real-cord grid refinement |
| `exp1.py` | Cases A–E at three levels vs equal-area disks, phase diagram, gradient sweep, OAT sensitivity |
| `exp2.py` | 2,700-field ensemble (CV, correlation length, 1x1 / 2x2 / 4x4 averaging) |
| `exp3.py` | uniform check, H5–H20 at k=120, Case D under parameter extremes (Table VI), lognormal closed form vs ensemble |
| `figs1.py`, `figs2.py` | figures |

Run `verify1.py`, `verify2.py`, `exp1.py`, `exp2.py`, then `exp3.py` (needs `exp2.json`), then the figure scripts.
Saved outputs: `*.json`.
