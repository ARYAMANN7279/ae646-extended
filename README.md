# Pressure or stream function? Neural-operator Darcy surrogates on high-contrast rock

Aryamann Srivastava, Varun Sathaye, Atishay Jain, Vedant S. Tiwari, Sathesh Mariappan
(Department of Aerospace Engineering, Indian Institute of Technology Kanpur, India)

## What to send

`submission/` holds the three final documents:

| File | What it is |
|---|---|
| `srivastava_aryamann_abstract.pdf` | One-page abstract for the 4th ERCOFTAC Workshop on Machine Learning for Fluid Dynamics (OpenReview, due 31 Dec 2026) |
| `srivastava_aryamann_major_results.pdf` | Major results: methods, all main tables and figures |
| `srivastava_aryamann_paper.pdf` | Full paper in Flow, Turbulence and Combustion format (same source as the Overleaf project) |

## Layout

| Folder | Contents |
|---|---|
| `abstract/` | LaTeX source of the abstract |
| `major_results/` | LaTeX source of the major-results document |
| `paper/` | LaTeX source of the paper (Springer Nature template, author-year references) |
| `figures/` | Every figure (one copy, used by all three documents) and the scripts that draw them from the stored results |
| `src/` | Finite-volume solver, models, training and scoring code |
| `kaggle/` | The Kaggle jobs that trained the models |
| `results/` | Stored results behind every number in the documents |
| `tests/` | Solver and stream-function checks (`python -m pytest tests -q`) |
| `data/` | Permeability maps and labels (not in git; rebuilt by `src/download_data.py`, `src/preprocess.py`, `src/drop.py labels`, `src/redistribution/egg.py`) |
| `old/` | The AE646 course project and the history of this extension, including the local-edit study that is not in the final documents |

## Where the numbers come from

- Low-contrast PDEBench study (pressure error against flux error, losses, Kendall tau): `src/drop.py`, `src/rank_study2.py`,
  `src/score_readout_runs.py`, results in `results/drop/`; PDEBench label check in `results/flux/pdebench_label_check_128.json`
  (`kaggle/kaggle_s10.py`).
- Pressure against stream-function output (SPE10, layer splits, contrast sweep, Egg, channel maps, loss ablations):
  `src/redistribution/dual.py`, results in `results/redistribution/verified/dual_*.json`.
- Perturbation (amplification) analysis: `src/redistribution/sensitivity.py`, `results/redistribution/verified/sensitivity.json`.

## Rebuilding the documents

```bash
python figures/make_fig_main.py; python figures/make_fig_variable.py; python figures/make_fig_drop.py; python figures/make_fig_paper.py
./build.sh
```
`build.sh` compiles the abstract, major results and paper with `tectonic` and writes the three PDFs straight into `submission/`.
The paper source is also on Overleaf, where the figures sit next to `main.tex`.
