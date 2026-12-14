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

## Flow redistribution study (`src/redistribution/`)

Follow-up plan: `updates/project update-1.pdf`. Verified numbers are in `results/redistribution/verified/`; an earlier
unverified draft of this study is in `old/redistribution_draft/` and should not be quoted.

**Plan status (14 Dec 2026)**

| Step | Status |
|---|---|
| 1. Locked test set | Done: 48 pairs, 12 outlet-matched (`reference_checks.json`) |
| 2. Internal signals, seen channel shapes | Done: 3 seeds, FNO and U-Net (`step2_id.json`) |
| 2. Unseen channel shapes, extra controls | Runs submitted, results pending |
| 3. SPE10 transfer | Done; a second rock dataset has not been tried |
| 3. Solver timings, repeated, one-time and step-by-step | Done (`solver.json`, `solver_serial.json`) |

**Claims in update 1, checked against this code**

| Claim | Verdict |
|---|---|
| Outlet-matched edits move opposite flow through the two branches | Holds. Outlet change below 1e-6, median branch shifts 8.1% (trunk) and 9.1% (bypass) on the locked set; the 14.1% in the update is one case from a different set |
| These edits change median tracer time by over 5% | Holds: 12 of 12 matched pairs on the locked set (the update says 9 of 12, on a different set) |
| Flux-trained models carry local flow information | Holds for response-paired training: forward-swap score 0.96 (FNO) and 0.88 (U-Net bottleneck), controls at or below 0.27. Pressure-only and static-flux FNO score 0.07 and 0.21. The paired loss contains the swap term, so the response-only control (pending) is needed before saying this appears without training for it |
| Swapped-response loss lowers branch-flow error | Branch magnitude error 0.07 to 0.02 (FNO) and 0.11 to 0.05 (U-Net) against static-flux training. This comparison also adds the ordinary response loss; the response-only control (pending) separates the two |
| Transfer to raw SPE10 stays weak even after adapting | Holds for raw SPE10. With contrast rescaled to the training range, adapted models do transfer in part (forward swap 0.58 FNO, 0.43 U-Net) |
| Exact local reuse wins on repeated edits, loses on one-time edits | Holds. Repeated: 0.11x (128^2) and 0.25x (192^2) the GMRES time. Mostly one-time: 7 to 17x slower when always reusing; the count-blind hybrid is 56% slower than GMRES at the same residual rule |
| "36.9 vs 36.1 ms/pair" on SPE10 (neural warm start) | Not checked here. In the source document this figure is for synthetic serial edits, not SPE10 |
| Linear probes, 36-channel swaps, "71 of 72", neural warm-start and coarse-correction timings, 5,376-edit timings | Not reproduced: the code for them is not in this repository |

**Step-by-step edits** (each edit applied on top of the earlier ones; exact reuse keeps every edited cell; all solutions pass
the accuracy check; time as a multiple of warm-started GMRES, local CPU, one thread)

| Grid | Same region, 4 / 8 / 16 steps | New region each step, 4 / 8 / 16 steps |
|---|---|---|
| 128^2 | 0.65 / 0.40 / 0.25 | 11 / 12 / 17 |
| 192^2 | 2.5 / 0.69 / not run | 28 / 32 / not run |

So reuse pays off only when a chain stays in one region long enough to repay the setup; with a new region each step the
cached system grows and it loses by an order of magnitude or more.

**Code (`src/`)**
- `clean_labels.py`: converged labels for the PDEBench split maps -> `data/clean/`.
- `stage4_ood.py`: shifted test sets and randomised-contrast training data; `DARCY_CLEAN=1` uses converged labels.
- `stage4.py`: training runner (`--test-npz`, `--flux-loss`, `--scale-equiv`, `--log-kappa`, `--save-pred`).
- `flux_audit.py`: pressure, flux, interface-band and mass-balance metrics.
- `vm_lanes.py`: job runner for the shared lab GPU box (idle cards only, temperature watchdog).
- `solvers.py`, `stage3_train.py`, `models.py`, `stage4_models.py`, `preprocess.py`, `data_cache.py`, `download_data.py`: shared pieces.

`data/` is git-ignored and regenerable.
