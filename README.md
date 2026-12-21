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
  and 8 to 13% error in late breakthrough time. H1 and PDE-residual losses give 2.4 to 4.2% flux error, the face-flux loss 1.7 to 2.9%.
  Pressure and flux errors rank models only weakly alike (`src/rank_study2.py`, Kendall tau 0.26 over 48 models).
- Effective permeability depends on the readout: for the same L2 predictions, the outlet column gives 8 to 14% error and an
  interior section or dissipated energy gives below 0.6% (`src/score_readout_runs.py`, `results/drop/readout_seeds.json`).
  Earlier outlet-based keff results were a boundary artefact and are not used.
- Final ERCOFTAC abstract: `abstract/srivastava_aryamann_main.pdf`; major results: `writeup/major_results/`.
- The exact files submitted on 17 Dec 2026: `submitted/`.

## Flow redistribution study (`src/redistribution/`)

Follow-up plan: `updates/project update-1.pdf`. Verified numbers are in `results/redistribution/verified/`.

**Plan status (15 Dec 2026)**

| Step | Status |
|---|---|
| 1. Locked test set | Done: 48 pairs, 12 outlet-matched (`reference_checks.json`) |
| 2. Internal signals, seen channel shapes | Done: 3 seeds, FNO and U-Net (`step2_id.json`) |
| 2. Unseen channel shapes, extra controls | Done: 3 seeds (`step2_ho_*.json`, `*_sup.json`). Success criterion only partly met, see below |
| 3. SPE10 transfer | Done |
| 3. Second rock dataset (Egg model, 4TU) | Done: 3 seeds (`step2_id_transfer_egg.json`) |
| Tracer time as a check on predicted fields | Done: seen and unseen bypass shapes (`step2_id_all.json`, `step2_ho_bypass_all.json`) |
| 3. Solver timings, repeated, one-time and step-by-step | Done (`solver.json`, `solver_serial.json`) |

**Claims in update 1, checked against this code**

| Claim | Verdict |
|---|---|
| Outlet-matched edits move opposite flow through the two branches | Holds. Outlet change below 1e-6, median branch shifts 8.1% (trunk) and 9.1% (bypass) on the locked set; the 14.1% in the update is one case from a different set |
| These edits change median tracer time by over 5% | Holds: 12 of 12 matched pairs on the locked set (the update says 9 of 12, on a different set) |
| Flux-trained models carry local flow information | Only weakly without the swap term. Forward-swap score on seen shapes is 0.96 (FNO) and 0.88 (U-Net bottleneck) with response-paired training, but 0.19 and 0.10 when the same response training omits the swap term, close to static-flux training (0.21, 0.08). The strong score comes from training for it |
| Swapped-response loss lowers branch-flow error | Not supported. The ordinary response loss alone gives the same branch magnitude error on seen shapes (FNO 0.02 vs 0.02, U-Net 0.06 vs 0.05 with the swap term). On the unseen bypass shape the swap term helps the FNO (0.46 to 0.31) |
| Transfer to raw SPE10 stays weak even after adapting | Holds for raw SPE10. With contrast rescaled to the training range, adapted models do transfer in part (forward swap 0.58 FNO, 0.43 U-Net) |
| Exact local reuse wins on repeated edits, loses on one-time edits | Holds. Repeated: 0.11x (128^2) and 0.25x (192^2) the GMRES time. Mostly one-time: 7 to 17x slower when always reusing; the count-blind hybrid is 56% slower than GMRES at the same residual rule |
| "36.9 vs 36.1 ms/pair" on SPE10 (neural warm start) | Not checked here. In the source document this figure is for synthetic serial edits, not SPE10 |
| Linear probes, 36-channel swaps, "71 of 72", neural warm-start and coarse-correction timings, 5,376-edit timings | Not reproduced: the code for them is not in this repository |

**Unseen channel shapes** (forward-swap score, 1 is exact; mean of 3 seeds)

| Training | Bent held out | Bypass held out | Straight held out |
|---|---|---|---|
| FNO, response-paired (with swap term) | 0.31 | 0.62 | 0.83 |
| FNO, response only | 0.10 | 0.15 | 0.18 |
| FNO, static flux | 0.12 | 0.11 | 0.17 |
| U-Net bottleneck, response-paired | 0.35 | 0.27 | 0.60 |
| U-Net bottleneck, response only | 0.05 | 0.06 | 0.17 |

- On the unseen bypass shape, swaps in the response-paired models move both branches in the right direction in 100% (FNO)
  and 96% (U-Net) of pairs. Branch direction is only defined for bypass maps.
- On unseen bent and straight shapes, the alternate-donor control (features from another pair) scores nearly as high as the
  true swap (0.30 vs 0.31 and 0.72 vs 0.83 for the FNO), so those swaps are not shown to be specific to the map.
- Ordinary accuracy on unseen shapes is poor on bent (flux error 41 to 49% for flux-trained FNOs) and bypass (27 to 31%).

**Classical approximate solvers on the same locked test set** (`baselines.json`, local CPU, `src/redistribution/baselines.py`)

| Method | Flux-change score | Branch size error | Time per edit |
|---|---|---|---|
| Exact solve on the 128 grid | 0.99 | 0.001 | 29 ms |
| GMRES, 2 iterations (unedited factorisation) | 0.99 | 0.01 | 5 ms |
| Coarse grid (2x) | 0.86 | 0.02 | 6 ms |
| Jacobi, 1000 sweeps | 0.46 | 0.49 | 57 ms |

The best surrogate (FNO with swap term) scores 0.97 on the same quantity, so on this grid a warm-started preconditioned
solver is at least as accurate. Surrogate inference time was not measured here, so no speed comparison is made.
Median tracer time is a weak check: keeping the old pressure with the new permeability already gets the direction of its
change right in every pair (error of the change 9%).

**Tracer time from predicted fields** (12 outlet-matched pairs, 3 seeds, share of particles that never reach the outlet)

| Models | Seen shapes | Unseen bypass shape |
|---|---|---|
| Classical baselines (one run on the locked set) | 0 to 5% lost | not run separately |
| FNO with swap term | 0% lost, change direction right in all pairs | 21% lost, median time several times too long |
| U-Net (middle layer) with swap term | 2% lost, direction right in 92% | 25% lost |
| Pressure-only models | up to 18% lost | 60 to 100% lost |

On seen shapes tracing works. On the unseen bypass shape the predicted pressures do not conserve flow, so particles
stall and the tracer times are not usable. The cause was not tested directly.

**Second rock dataset** (Egg model: 100 channelised realisations, 64 crops from distinct realisations, nearest-upsampled
to 128; models trained on the synthetic benchmark only; forward-swap score and flux error)

| Model | Zero-shot | After adapting (24 crops, 20 epochs) |
|---|---|---|
| FNO with swap term | 0.05, flux error 88% | 0.33, flux error 44% |
| U-Net (middle layer) with swap term | 0.04, 126% | 0.29, 34% |
| FNO, response only / static flux | -0.01 / -0.05 | 0.06 / 0.05 |
| U-Net, response only / static flux | -0.06 / -0.04 | 0.01 / 0.03 |
| FNO, pressure only | -2.7, 1142% | not adapted |

The same pattern as SPE10: nothing transfers zero-shot, and adapting recovers a moderate swap score only with the swap
term. Flux errors stay above 30% on this data.

Summary figure: `writeup/fig_redistribution.pdf` (a: swap score by shape, b: classical vs models, c: Egg data, d: tracer particles lost).

**Step-by-step edits** (each edit applied on top of the earlier ones; exact reuse keeps every edited cell; all solutions pass
the accuracy check; time as a multiple of warm-started GMRES, local CPU, one thread)

| Grid | Same region, 4 / 8 / 16 steps | New region each step, 4 / 8 / 16 steps |
|---|---|---|
| 128^2 | 0.65 / 0.40 / 0.25 | 11 / 12 / 17 |
| 192^2 | 2.5 / 0.69 / not run | 28 / 32 / not run |

So reuse pays off only when a chain stays in one region long enough to repay the setup; with a new region each step the
cached system grows and it loses by an order of magnitude or more.

**Long edit streams** (`solver_stream_length.json`: 2,000 edits of random strength in one region, local CPU, one thread;
all 320 checks against a direct solve pass)

| Grid | Setup, once | Reuse per edit | GMRES per edit | Total time, reuse / GMRES, after 10 / 30 / 100 / 300 / 1000 / 2000 edits |
|---|---|---|---|---|
| 128^2 (3 regions) | 0.12 s | 0.56 ms | 6.7 ms | 1.97 / 0.70 / 0.27 / 0.15 / 0.10 / 0.095 |
| 192^2 (1 region) | 0.67 s | 2.3 ms | 21 ms | 3.90 / 1.37 / 0.40 / 0.22 / 0.15 / 0.14 |

**Zero-shot at 256x256** (in `step2_id.json`; models trained at 128 with the swap term, mean of 3 seeds): the FNO keeps 4.5% flux
error, forward-swap 0.82 and reverse 0.83; the U-Net (middle layer) fails, with 57% flux error and a negative swap score.

**Training directly on raw SPE10** (`spe10_direct_*.json`: from scratch, 165 pairs from 55 layers, tested on 60 pairs from 20 layers
held out in contiguous blocks, median contrast about 6.6 decades; mean of 3 seeds)

| Model | Pressure error | Flux error (x true flux) | Forward-swap score |
|---|---|---|---|
| FNO, pressure only / static flux / response / swap term | 23 / 51 / 59 / 58% | 1888 / 289 / 102 / 142 | -486 / -94 / -8.4 / -17 |
| U-Net, pressure only / static flux / response / swap term | 18 / 52 / 60 / 59% | 871 / 256 / 229 / 257 | -94 / -31 / -2.3 / -2.7 |

Direct multi-contrast training does not give usable fluxes at this data and model size.

Full manuscript: `writeup/manuscript/manuscript.pdf`.

**Pressure output versus stream-function output** (`dual_*.json`, `src/redistribution/dual.py`: same FNO backbone, maps, splits,
seeds; same-grid finite-volume targets; mean of 3 seeds)

| | Uniform-flow guess | Pressure | Stream function |
|---|---|---|---|
| Raw SPE10, median flux error | 116% | 1040% | 75% |
| Raw SPE10, particles lost | 0% | 91% | 3.6% |
| Unseen bypass, median flux error | 86% | 29% | 34% |
| Unseen bypass, particles lost | 0% | 16% | 0.3% |
| Unseen bypass, median arrival-time error (range over seeds) | 261 to 556% | 6 to 933% | 12 to 15% |

Loss ablations on raw SPE10 (median flux error): pressure with 10x flux weight 1030%, pressure with flux loss only 940%,
stream function with no flux term 89%.

Contrast sweep (`dual_spe10_alpha*.json`, FNO, k -> (k/kmax)^alpha, 3 seeds): median flux error pressure / stream function
35% / 26% (alpha 0.25), 115% / 50% (0.5), 1040% / 75% (1).

U-Net backbone (`dual_*_unet.json`, same maps and splits, 3 seeds): raw SPE10 median flux error 3070% (pressure, mean of nine runs: 1170 to 4470%; pressure field error 41 to 60%) against
59% (stream function, six runs: 48 to 65%), 39% with the true total flow imposed (uniform flow 86%); particles lost 97% against 2.1%. Unseen
bypass channel: 18% (pressure) against 45% (stream function) flux error, particles lost 1.9% against 0.04%.

**Code (`src/`)**
- `clean_labels.py`: converged labels for the PDEBench split maps -> `data/clean/`.
- `stage4_ood.py`: shifted test sets and randomised-contrast training data; `DARCY_CLEAN=1` uses converged labels.
- `stage4.py`: training runner (`--test-npz`, `--flux-loss`, `--scale-equiv`, `--log-kappa`, `--save-pred`).
- `flux_audit.py`: pressure, flux, interface-band and mass-balance metrics.
- `vm_lanes.py`: job runner for the shared lab GPU box (idle cards only, temperature watchdog).
- `solvers.py`, `stage3_train.py`, `models.py`, `stage4_models.py`, `preprocess.py`, `data_cache.py`, `download_data.py`: shared pieces.

`data/` is git-ignored and regenerable.

## Full paper (first draft, 21 Dec 2026)
`paper/` holds the Flow, Turbulence and Combustion (Springer Nature `sn-jnl`) draft built from the major results; `paper_ftac_overleaf.zip` is the same project ready to upload to Overleaf. The LLM-use acknowledgement is a placeholder for the authors to confirm.

## Additional SPE10 layer splits (21 Dec 2026)
Two further layer splits (cyclic shift of 29 and 58 layers), three seeds each, FNO and U-Net: pressure 350-1010% vs stream function 55-83% flux error; ratio 6 to 11. Results in results/redistribution/verified/dual_spe10_split{1,2}_{fno,unet}.json.

## Second reservoir model: Egg (22 Dec 2026)
Trained on Egg (64 windows, split by realisation 44/8/12): FNO pressure 35% vs stream 28%, U-Net 20% vs 17%; particles lost 6-13% vs 0%. Trained on SPE10 and applied to Egg without retraining: FNO 146% vs 80%, U-Net 162% vs 98% (uniform with exact flow 47%). Files: dual_egg_{fno,unet}.json, dual_spe10_egg_transfer_{fno,unet}.json. The transfer jobs also retrained the SPE10 models; the FNO reproduced its earlier numbers exactly, the U-Net runs are added to the U-Net means.
