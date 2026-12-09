# AE646 extended: flux and label fidelity of Darcy neural operators

Research extension of the AE646 course project (team PINNacles). The course work is in `old/`
(stages 1 to 4, report, poster, earlier abstracts, results). The current work lives at the top level.

**Question.** Darcy neural operators (FNO, U-Net, DeepONet) are judged on pressure error only.
How accurate are the quantities that are actually used, namely the flux q = -k grad u and local mass balance,
and how good are the PDEBench Darcy labels themselves?

**Findings so far**
- Flux error is 3.5 to 10 times the pressure error (`src/flux_audit.py`, `results/flux/flux_audit_test.json`).
- PDEBench 2D Darcy labels differ by 4.9% from the converged solution of the stated problem at native 128x128,
  while our solver self-converges to 0.06% (`kaggle/kaggle_s10.py`, `results/flux/pdebench_label_check_128.json`).
- Pressure-drop study (`src/drop.py`, `results/drop/`): with the L2 loss, 0.2% pressure error comes with over 10% face-flux error
  and 8 to 12% error in late breakthrough time. H1 and PDE-residual losses give 2.4 to 4.2% flux error, the face-flux loss 1.7 to 2.9%.
  Pressure and flux errors rank models only weakly alike (`src/rank_study2.py`, Kendall tau 0.26 over 48 models).
- Effective permeability depends on the readout: for the same L2 predictions, the outlet column gives 9 to 13% error and an
  interior section or dissipated energy gives below 0.6% (`src/score_readout_runs.py`, `results/drop/readout_seeds.json`).
  Earlier outlet-based keff results were a boundary artefact and are not used.
- Draft ERCOFTAC abstract: `abstract/`.

**Code (`src/`)**
- `clean_labels.py`: converged labels for the PDEBench split maps -> `data/clean/`.
- `stage4_ood.py`: shifted test sets and randomised-contrast training data; `DARCY_CLEAN=1` uses converged labels.
- `stage4.py`: training runner (`--test-npz`, `--flux-loss`, `--scale-equiv`, `--log-kappa`, `--save-pred`).
- `flux_audit.py`: pressure, flux, interface-band and mass-balance metrics.
- `vm_lanes.py`: job runner for the shared lab GPU box (idle cards only, temperature watchdog).
- `solvers.py`, `stage3_train.py`, `models.py`, `stage4_models.py`, `preprocess.py`, `data_cache.py`, `download_data.py`: shared pieces.

`data/` is git-ignored and regenerable.
