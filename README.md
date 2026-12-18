---
title: Spinal Cord Oxygen PDE
emoji: 🧠
sdk: docker
app_port: 7860
---
# Spinal cord oxygen PDE (Team Synapse, Cairo University)

Code for the paper *Assessing the Sufficiency of Perfusion Measurements for Estimating Spinal Cord Tissue Hypoxia: A PDE-Based Oxygen Transport Model*.
Archived at Zenodo: doi 10.5281/zenodo.24858334.

| Folder | What it is |
|---|---|
| [`code/`](code/) | Research code: solver, perfusion patterns, verification, experiments, figures, saved `*.json` results. Reproduces every table and figure of the paper. |
| [`app/`](app/) | Web app: upload your own T2w cervical MRI, pick a cord level, set a perfusion pattern, solve tissue PO2. |

## Run the app
    cd app/backend
    pip install -r requirements.txt
    uvicorn main:app --port 8000      # open http://127.0.0.1:8000

## Reproduce the paper
See [`code/README.md`](code/README.md). The MRI comes from OpenNeuro ds004507 (CC0), subject sub-002, session headNormal.

Research and teaching tool. Not for clinical use. Parameters are brain/rodent proxies and perfusion fields are synthetic.
