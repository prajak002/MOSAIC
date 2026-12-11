# MOSAIC

Research code and documents for MOSAIC: physical world models and set-valued physical twins reconstructed from real
observation. This repository records the work as it actually happened, including failed gates. Nothing here claims a
result that is not backed by a logged run.

## Status (2026-12-11)

| Item | Status |
|---|---|
| Slice 1 / Slice 2 (synthetic identifiability, Gaussian world models) | Completed earlier; see `RESULTS_slice1.md`, `slice2/`, `paper/` |
| RBO-Dyn Gate 0 (pre-registered data-quality gate on the RBO dataset) | **FAILED** (2 of 78 sequences clean); see `mosaic3d/GATE0_RESULTS.md`. Criteria unchanged. |
| RBO-Dyn v2 architecture and protocol | Proposed, **not frozen**; awaiting independent review |
| Set-valued twin direction (K1 geometry->mechanics, K2 calibrated counterfactual regions, K3 response-targeted disambiguation) | Research report and methodology revision written; **no implementation yet** |
| `paper_settwin/` | Manuscript in registered-report form; **all K1-K3 result tables are empty, pending** |
| `mosaic3d/viz/` | Motivation clip: real RBO footage vs replay of the dataset's existing object model (not a MOSAIC result) |

## Layout

- `*.py` (top level), `RESULTS_slice1.md`, `GATES.md`: slice 1.
- `slice2/`: slice 2 (MJX/Gaussian experiments, gates).
- `real2twin/`: real-dataset audits (Physics 101, IDPP, ...).
- `mosaic3d/`: RBO loader, Gate 0, diagnostics, RBO-Dyn v1/v2 specs, results JSON.
- `MOSAIC3D_BLUEPRINT.md`, `MOSAIC_SETTWIN_REPORT.md`, `MOSAIC_METHOD_REVIEW_V2.md`: research direction documents.
- `paper/`: earlier MOSAIC manuscript. `paper_settwin/`: set-valued twin manuscript (registered report).

## Data

The RBO dataset (Martin-Martin, Eppner, Brock, IJRR 2019; CC BY 4.0; Zenodo record 1036660) is not redistributed here.
Model checkpoints are excluded.
