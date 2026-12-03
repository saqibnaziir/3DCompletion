# Changelog

Newest first. Each entry lists code changes and experiments, with where outputs live (outputs themselves are not tracked).

## 2026-12-03: Exp8 DFAUST split changed from 3/2 to 4/1 subjects
- Three training bodies were too few to learn identity, so the split is now 4/1. The test subject is 50027 (seed 2026). Training uses 50002, 50007, 50009 and 50026: 2,217 meshes, 1,773 / 444 train/val. The test motions are unchanged (punching, jumping_jacks), and every frame of the unseen cells is used.
- Cells: ref 717, a 1,701, b 1,146, c 246 samples. Leakage and processed-cache checks pass. The PCA prior now uses 4 cross-fitted folds of 1 subject; its error on held-out subjects drops from about 37 to about 30 mm (smoke run).
- Training estimate: about 2.7 min per epoch, so 600 epochs take about 27 h per network. Nothing has been trained on the old split.

## 2026-12-03: Exp8, DFAUST (subject, motion) split set up: PCA, deterministic U-Net, diffusion
- New local folder `research/revision/exp8_dfaust/`: `make_split.py` (the DFAUST version of the COMA Exp2 split), `step1_pca.bat` … `step5_avg5.bat`, `compare_exp8.py` and a README. New configs `research/configs/config_dfaust_exp8_{det,diff}.cfg`. Outputs go to `revision/exp8_dfaust/`.
- Data on disk: 5 male DFAUST subjects, 14 motions, 3,487 meshes (stride 6). Test subjects 50002 and 50027 (random, seed 2026); test motions punching and jumping_jacks. `ref` holds out seen/seen frames with `t % 100 >= 90` (the COMA x91–x00 rule). Training + validation: 1,618 meshes (1,294 / 324). Cells: ref 516, a 1,869, b 762, c 630 samples, with the same 3 mask types and 5–40% holes as COMA. Leakage and processed-cache checks pass.
- Shared scripts gained options; their COMA defaults are unchanged. `check_processed.py` takes `--config_file`/`--exp_root`, and its mean check is now exact (it replays the seed-1 shuffle). `pca_completion.py` takes `--split_root`, `--out_dir`, `--n_tune_subjects` and `--sigma_grid`. `build_pca_prior.py` takes `--split_list`, `--out_dir` and `--chosen`, and its SVD rank is clamped. `avg_samples_exp4.py` takes `--config_file`/`--bench_root`.
- Smoke-tested end to end (PCA, prior build, 20-batch training and evaluation of Det and Diff). Measured about 2 min per epoch, so 600 epochs take about 20 h per network. No results yet.

## 2026-12-02: Exp7, fine-detail metrics on cell c (all methods)
- New local scripts in `research/revision/exp7_fine_metrics/`: `gen_completions.py` saves completed meshes (Det, Exp4 ×5 samples, Exp2, PCA); `score_fine_metrics.py` scores them; `run_exp7.bat <cell>` runs everything. The 3DGeoMeshNet and FaceCom Exp2 evaluators got `--save_meshes_dir`. Uses the official FLAME masks and the MediaPipe landmark embedding (`data/FLAME/`, not tracked).
- Metrics, on missing vertices only: error per FLAME region (lips, nose, eyes, forehead, ears, neck, scalp); mouth opening/width and eye opening error (absolute and signed), only where the hole affects them; mouth open/closed agreement; 105-landmark error; detail ratio (uniform Laplacian, 1 = GT); mean-curvature error (cotangent Laplacian).
- Outputs: `revision/exp7_fine_metrics/results/c/{summary.txt, per_case.csv, medians_baseline_subset.txt}`.
- Cell c, full cell (492 cases), means:

  | | Det | Exp4 avg5 | Exp4 1 sample | Exp2 | PCA |
  |---|---|---|---|---|---|
  | lips mm | 1.457 | **1.370** | 1.540 | 2.485 | 1.810 |
  | nose mm | 0.769 | **0.753** | 0.944 | 1.191 | 1.279 |
  | eyes mm | 0.713 | **0.698** | 0.821 | 1.010 | 1.353 |
  | mouth opening err mm | 1.154 | **0.977** | 1.022 | 2.219 | 1.073 |
  | mouth width err mm | 1.147 | **1.044** | 1.062 | 2.149 | 1.280 |
  | mouth width bias mm | −0.937 | −0.458 | **−0.382** | −1.851 | −0.521 |
  | landmark mm | 1.152 | **1.093** | 1.234 | 1.845 | 1.413 |
  | detail ratio | 0.969 | 0.974 | **0.994** | 0.980 | 1.138 |
  | curvature err 1/m | 56.53 | **56.34** | 69.34 | 79.75 | 108.88 |
- On the 150-case baseline subset (medians, because FaceCom blows up on some cases): missing L2 Det 1.58, Exp4 avg5 1.50, 3DGeoMeshNet 3.88, FaceCom 5.07 mm; lips 0.80 / 0.69 / 8.57 / 8.45 mm; curvature error 54 / 55 / 119 / 169 1/m. Both baselines are 3–10× worse on every region and expression measure.
- Findings: the mean of 5 Exp4 samples is best or tied on almost every fine measure. Det is systematically too narrow at the mouth (−0.94 mm) and slightly smooth (detail ratio 0.97), and a single diffusion sample keeps the most detail (0.99) but is noisier. PCA is about 14% too rough.

## 2026-12-02: Exp6b, mean of K Exp4 samples vs the deterministic twin (cell c)
- New `research/revision/exp6_deterministic/avg_samples_exp4.py` (local). For each benchmark sample it draws K Exp4 completions and scores each sample, the mean of the first k samples, normals, and the per-vertex spread (saved per vertex to `vertex/*.npz` for E1/E2). Resumable.
- Cell c, 492 samples, K=5 (`revision/exp6_deterministic/results/compare_avg5_c.txt`). Missing-region mm:

  | | K=1 | K=2 | K=3 | K=5 | Det |
  |---|---|---|---|---|---|
  | all | 1.798 | 1.671 | 1.629 | **1.592** | 1.637 |
  | scatter | 0.375 | 0.341 | 0.329 | 0.318 | **0.317** |
  | patch | 2.290 | 2.104 | 2.058 | **2.008** | 2.078 |
  | plane cut | 2.730 | 2.568 | 2.499 | **2.449** | 2.517 |
- Averaging closes the gap. The K=5 mean is −11.5% vs one sample and −2.8% vs Det (p=0.03; better on 49% of rows, so close to a tie). Hole normals: 4.86° vs Det 4.99° vs one sample 5.75°. Fitting err(K) = 1.542 + 0.257/K gives a K→∞ limit of about 1.54 mm. This confirms the explanation: one sample pays the sampling variance, and the mean removes it.
- Spread vs per-vertex error: median per-sample Spearman ρ = 0.68 (scatter 0.78, patch 0.56, plane 0.65).
- Note: sample 1 is not identical to the saved Exp4 run, because the RNG stream differs (that run went ref→c). K=1 gives 1.798 here vs 1.776 there, i.e. sampling noise.

## 2026-12-01: Exp6 results, the deterministic twin of Exp4 beats the diffusion model
- `det_exp4` was trained for 300 epochs (Nov 29 12:08 to Dec 1 13:43). The best-val checkpoint was saved Dec 1 08:39. It was tested on all four Exp2 cells, 7,068 samples.
- Missing-region L2 in mm, paired over the full benchmark (`revision/exp6_deterministic/results/compare_det_exp4.txt`):

  | cell | Det (no diffusion) | Exp4 | Exp2 | PCA | Det vs Exp4 |
  |---|---|---|---|---|---|
  | ref | **0.314** | 0.422 | 1.678 | 0.338 | −25.7% (better on 95% of rows) |
  | a | **1.592** | 1.782 | 2.213 | 2.227 | −10.7% (85%) |
  | b | **0.480** | 0.557 | 1.816 | 0.501 | −13.9% (86%) |
  | c | **1.637** | 1.776 | 2.407 | 2.228 | −7.8% (79%) |
- The deterministic model is also better on hole normals (−11 to −21%) and seam normals in every cell, and on every hole type. All p < 1e-23. A single diffusion sample is therefore worse on accuracy and on surface quality. The deterministic model also beats PCA in every cell; PCA keeps only cell b patch and plane holes (0.587 / 0.590 vs 0.605 / 0.623).
- Consequence for the paper: diffusion cannot be justified by accuracy from a single sample. Next, compare against the mean of K diffusion samples, then decide the framing.

## 2026-11-29: Exp6 (reviewer B2), deterministic graph U-Net without diffusion (ready to train)
- New `utils.diffusion.DirectRegression`, a drop-in replacement for `GaussianDiffusion`. The same `GraphUNetDenoiser` (identical parameter count), conditioning, weighted x0 MSE, geodesic depth ramp and normal loss are trained to map the partial mesh to the complete mesh in one forward pass. The noise input is zeros and t is fixed at 0. At test time the known vertices are copied from the input. The output is deterministic, so it gives no uncertainty.
- `train_diffusion.py --deterministic` and `evaluate_benchmark.py --deterministic` use it (needs `--param x0`). Checkpoints go to `regress_x0[_tag]`.
- Two matched arms (local `research/revision/exp6_deterministic/`, configs `research/configs/config_det_exp{2,4}.cfg`):
  - `det_exp4`: twin of Exp4 (with PCA prior).
  - `det_exp2`: twin of Exp2 (no prior).
  - Both use the same epochs (300), batch (4), seed (1) and loss flags as their diffusion counterparts, and both are tested on the same four Exp2 cells.
- Smoke-tested end to end for both arms (5 batches, then 3 test samples). The smoke outputs were deleted.
- Output: `revision/exp6_deterministic/`.

## 2026-11-29: Exp5 results, FaceCom on the Exp2 split
- FaceCom was trained for 100 epochs. The best-on-val checkpoint is from epoch 97. Evaluation ran on every 2nd subset mesh, 150 samples per cell, at about 2.6 min per sample.
- Missing-region L2 in mm on the 150 rows FaceCom covers, paired across all arms (`revision/exp2_baselines/results/compare_all_baselines.txt`):

  | cell | 3DGeoMeshNet | FaceCom | PCA | Exp2 | Exp4 |
  |---|---|---|---|---|---|
  | ref | 1.657 | 8.050 | **0.325** | 1.521 | 0.417 |
  | a | 3.518 | 8.950 | 2.162 | 2.160 | **1.739** |
  | b | 2.172 | 10.482 | **0.434** | 1.659 | 0.482 |
  | c | 4.148 | 9.466 | 2.210 | 2.428 | **1.772** |
- FaceCom's mean is driven by divergent fits. In 11–22 of the 150 samples per cell, all of them patch or plane holes, the error is above 20 mm (max 106 mm). Its median error is 2.6–5.1 mm, still the worst of all arms. Excluding those samples, it is 3.1–5.2 mm, and Exp4 still beats it in every cell. Exp4 beats FaceCom on 99–100% of rows.
- Caveat: these blow-ups come from FaceCom's own unmodified fitting stage. They need a look, and a median should be reported alongside the mean, before the number goes in the paper.

## 2026-11-27: Exp5 results, 3DGeoMeshNet on the Exp2 split
- 3DGeoMeshNet was trained for 300 epochs. The best-on-val checkpoint is from about epoch 181 (val L1 0.0377). After the machine shut down overnight, evaluation resumed at cell c sample 149 and completed all four cells (300 samples each).
- Missing-region L2 in mm, paired over the same rows (from `compare_baselines_exp2.py`):

  | cell | 3DGeoMeshNet | PCA | Exp2 | Exp4 | Exp4 vs 3DGeoMeshNet |
  |---|---|---|---|---|---|
  | ref | 1.849 | **0.359** | 1.618 | 0.448 | −75.8% (wins 96%) |
  | a | 3.583 | 2.189 | 2.221 | **1.761** | −50.9% (wins 93%) |
  | b | 2.335 | **0.479** | 1.757 | 0.535 | −77.1% (wins 95%) |
  | c | 4.120 | 2.234 | 2.448 | **1.791** | −56.5% (wins 95%) |
- Exp4 beats 3DGeoMeshNet in every cell and on every hole type (all p < 1e-45). 3DGeoMeshNet is worst on every metric, including seam-normal error (6.4–11.3° vs 1.3–3.4° for Exp4).
- Output: `revision/exp2_baselines/results/3dgeomeshnet/`, `revision/exp2_baselines/results/compare_3dgeomeshnet.txt`.

## 2026-11-26: Exp5, 3DGeoMeshNet and FaceCom on the Exp2 split (ready to run)
- New `Compattators/exp2_baselines/` (local). Both baselines are retrained on the Exp2 training set, so the 2 test actors and the 2 test expressions are never seen. They are tested on the four Exp2 cells with the same masks and metrics as Exp2, PCA and Exp4.
  - `stage_exp2_data.py`: the exact Exp2 train/val partition (10,744 / 2,686), re-normalised to mean and std. The template is the Exp2 training mean.
  - `make_subset.py`: a fixed set of 100 meshes per cell × 3 masks, with genuine holed meshes.
  - `train_*_exp2.py`: each baseline's own trainer, unmodified.
  - `eval_*_exp2.py`: same protocol as the paper table (holed mesh → their own pipeline, known region copied from ground truth). Results are resumable. 3DGeoMeshNet also has `--protocol oracle`.
  - `compare_baselines_exp2.py`: paired comparison against Exp2, PCA and Exp4.
  - Run with `run_3dgeomeshnet_exp2.bat` and `run_facecom_exp2.bat`.
- Smoke-tested end to end with 1-epoch models: staging, subset, training, and both evaluators.
- Measured cost: 3DGeoMeshNet takes 2.5 min/epoch and 20 s/sample. FaceCom takes 4.6 min/epoch and about 2 min/sample, so FaceCom runs on every 2nd subset mesh (150 samples per cell).
- Output: `revision/exp2_baselines/`.

## 2026-11-14: Exp4 qualitative figure (cell c)
- New `research/revision/exp4_pca_prior/qualitative_exp4.py` (local). It shows Input, ground truth and the Exp2 / PCA / Exp4 completions, with error maps on one shared colour scale. Rows are not cherry-picked. For each hole type it takes the mesh whose Exp4 gain is closest to that type's median, and it adds one typical mesh where Exp4 loses to PCA. Each diffusion model draws 5 samples per mask, and the figure shows the median-error sample. Completed meshes are saved as .ply for MeshLab.
- Output: `revision/exp4_pca_prior/figures/qualitative_c.{png,pdf}` and `meshes_c/`. Other cells: `--cell a|b|ref`.
- What it shows on cell c: Exp4 removes Exp2's large failures on big holes (plane cut 4.11 → 3.00 mm, the red cheek and neck regions). It also keeps Exp2's clean result on scatter holes (0.35 mm), where PCA leaves blotchy errors (1.46 mm). On large holes Exp4 and PCA are close. The 20% gain over PCA in cell c comes mostly from scatter holes (0.375 vs 1.466 mm) and plane cuts (2.695 vs 2.938). Patches are a tie (2.258 vs 2.281).

## 2026-11-14: Exp4 results (PCA prior + residual diffusion)
- Missing-region L2 in mm, paired over the same rows (from `compare_exp4.py`):

  | cell | Exp2 | PCA | Exp4 | Exp4 vs Exp2 | Exp4 vs PCA |
  |---|---|---|---|---|---|
  | ref | 1.678 | **0.338** | 0.422 | −74.9% | +24.8% (wins 29% of rows) |
  | a | 2.213 | 2.227 | **1.782** | −19.5% (wins 74%) | −20.0% (wins 78%) |
  | b | 1.816 | **0.501** | 0.557 | −69.3% | +11.3% (wins 40%) |
  | c | 2.407 | 2.228 | **1.776** | −26.2% (wins 84%) | −20.3% (wins 80%) |

  All differences are significant (Wilcoxon p < 1e-10).
- Unseen subjects (a, c): Exp4 is best on every hole type and every metric. It keeps the diffusion model's strengths (scatter 0.36 vs PCA 1.45 mm; seam normals 3.13 vs PCA 5.67°) and improves on PCA's large-hole results (plane cut in a: 2.744 vs PCA 2.922 vs Exp2 3.486 mm).
- Seen subjects (ref, b): far better than Exp2, and better than PCA on scatter holes (ref 0.188 vs 0.214). It is still about 0.1–0.15 mm worse than PCA on patch and plane-cut holes. Likely cause: there the full-model residual is only about 0.3 mm, and sampling adds noise of a similar size. Next things to try: average several samples, and adjust `prior_full_prob`.
- Single seed, one sample per mask, best-validation EMA weights (epoch 248).

## 2026-11-14: Exp4 training finished
- 300/300 epochs, no NaNs. Validation loss is still going down slowly (epochs 201–250 mean 0.0508, 251–300 mean 0.0475). The best-validation EMA checkpoint is from epoch 248 (0.0384). This loss is in residual units, so it cannot be compared with Exp2's loss. Residual std: 1.24 / 1.43 / 1.52 mm.
- The trained checkpoint was smoke-tested on 6 samples of cell a and ran end to end.
- New `research/revision/exp4_pca_prior/compare_exp4.py` (local). It compares Exp2, PCA and Exp4 row by row on each cell: means of all four metrics, a Wilcoxon test on the missing-region error, and a breakdown by hole type.

## 2026-11-12: Exp4 (PCA prior + residual diffusion), ready to train
- Idea: a PCA model completes the global shape in closed form. The diffusion Graph U-Net then generates only the residual (true face − PCA face) inside the hole, conditioned on the PCA face as 3 extra input channels (`in_ch` 7 → 10). Known vertices: residual exactly 0, so they stay exact.
- New `utils/pca_prior.py`: `PCAPrior` holds the PCA models and does the batched MAP fit on the GPU (K = 300, σ = 3 mm, both from the Exp3 held-out-subject tuning on training data).
- New `research/revision/exp4_pca_prior/build_pca_prior.py` (local). It replays the seed-1 80/20 shuffle; all 13,430 processed meshes match their source files exactly (0 mm). It then splits the 10 training subjects into 5 folds of 2 (seed 2026) and fits one PCA without each fold (cross-fitted), plus a full model on all 10,744 training meshes. Prior error on 300 masked validation meshes: cross-fitted 2.466 mm, full 0.327 mm, matching PCA on unseen (Exp3 a/c) and seen (ref) people. Output: `revision/exp4_pca_prior/pca_prior.pt`.
- `scripts/train_diffusion.py`: new `--pca_prior`, `--prior_full_prob` (default 0.5: half of the training samples get the full-model prior, so the network also learns the seen-subject regime used for test cells ref and b), and `--max_batches` (debug). The residual is standardised by its own per-axis std (about 1.4 mm, estimated on 100 training batches and kept on `--resume`). The normal loss acts on prior + residual, the same quantity as in Exp2. Without `--pca_prior` the code path is unchanged.
- `utils/completion_dataset.py`: samples carry `sample_idx`, which selects the cross-fitted model. `scripts/infer_diffusion.py`: `build_denoiser(in_ch=)`, new `complete_with_prior` (uses the full PCA model). `scripts/evaluate_benchmark.py` switches to it when `diffusion_scale.pt` names a prior.
- Checks: the 5-batch training and 3-sample evaluation smoke tests ran end to end. Exp2 evaluation reproduces its stored `per_sample.csv` rows exactly, so the plain model is unaffected.
- Run: `research\revision\exp4_pca_prior\train_exp4.bat` (same settings as `train_exp2.bat` plus the prior; 300 epochs), then `test_exp4.bat` (the four Exp2 cells). Config `research/configs/config_diffusion_exp4_pcaprior.cfg` differs from the Exp2 config only in `checkpoint_dir`. Outputs go to `revision/exp4_pca_prior/{checkpoints,results}/`.
- Side note: the normal loss (Exp2 and Exp4) takes normals of the mean-subtracted offset field, not of the mesh (`normal_cosine_loss` gets `x0 * sigma` without the template mean). Kept as is so Exp4 differs from Exp2 only by the prior.

## 2026-11-07: Exp3 PCA (subject-tuned) results vs Exp2 model
- Tuning picked K = 1000 and σ = 3 mm (held-out-subject error 2.440 mm). K is on the edge of the grid, but at σ = 3 mm the curve is flat from K = 300 (2.442), so a wider grid would not change anything. Missing-region L2 in mm, paired over the same rows:

  | cell | ours | PCA | ours better on | scatter (ours / PCA) | patch | plane cut |
  |---|---|---|---|---|---|---|
  | ref | 1.678 | **0.338** | 0.5% | 0.319 / **0.214** | 2.074 / **0.390** | 2.642 / **0.411** |
  | a | 2.213 | 2.227 | 61.6% | **0.378** / 1.446 | 2.775 / **2.312** | 3.486 / **2.922** |
  | b | 1.816 | **0.501** | 7.9% | 0.367 / **0.326** | 2.299 / **0.587** | 2.783 / **0.590** |
  | c | 2.407 | 2.228 | 55.7% (p = 0.84) | **0.409** / 1.466 | 2.919 / **2.281** | 3.895 / **2.938** |

- On unseen subjects the two tie overall (a: −0.6%, c: +8% for PCA). PCA wins on large patch and plane-cut holes by 0.5–1 mm, and the model wins on scatter holes by about 1 mm. Seam normals are better for the model in a and c (3.20 vs 5.67°, 3.55 vs 5.88°). With a seen subject (ref, b), PCA is better by 4–6×.

## 2026-11-07: Exp3 PCA re-tuned on held-out subjects
- `pca_completion.py` now shares only the split with Exp2: the 13,430-mesh training list and the four test benchmarks (same meshes, same masks). It no longer uses Exp2's 80/20 train/val split or `norm_completion.pt`.
- K and σ are chosen on 2 held-out training subjects (seed 2026: `FaceTalk_170809_00138_TA`, `FaceTalk_170904_03276_TA`, 3,021 meshes), with PCA fitted on the other 8. The grid is wider: K up to 1000, σ from 0.1 to 30 mm. PCA is then refitted on all 13,430 meshes. Output: `revision/exp3_baselines/pca_subject_tuned/`. The earlier frame-tuned results stay in `revision/exp3_baselines/pca/` for the record.

## 2026-11-07: Exp3 PCA results vs Exp2 model
- Validation tuning picked K = 700 and σ = 0.1 mm, both on the edge of the grid. Validation error was 0.13 mm, because the validation meshes are frames of the training subjects. Missing-region L2 in mm (same rows, paired):

  | cell | ours | PCA | ours better on |
  |---|---|---|---|
  | ref (seen/seen) | 1.678 | **0.150** | 0% of samples |
  | a (unseen subject) | **2.213** | 2.958 | 82% |
  | b (unseen expression) | 1.816 | **0.321** | 0% |
  | c (both unseen) | **2.407** | 2.969 | 76% (plane cut n.s., p = 0.21) |

- No file leakage: 0 training files contain a test subject or test expression. Cell a is the control: PCA does not drop to near zero there.
- Diagnostic on cells a and c (300 random rows each, σ chosen on test data, so oracle and not for reporting): with σ = 3 mm, PCA reaches 2.20 mm (a) and 2.23 mm (c). On the same rows the model gets 2.27 and 2.31. The unseen-subject margin depends on the PCA regularisation, so the tuning must hold out subjects.

## 2026-11-07: Exp3 (baseline comparison on the Exp2 split): PCA baseline
- New `research/revision/exp3_baselines/pca_completion.py` (local, untracked). A linear PCA shape model fitted on exactly the 10,744 Exp2 training meshes: it replays the seed-1 80/20 shuffle of `process()`, and the result matches `norm_completion.pt` to 0.0009 mm. Completion is a MAP fit of the coefficients to the known vertices with a Gaussian prior; known vertices are kept exactly. K and σ are chosen on masked validation meshes (200 meshes × 3 strategies, 5–40% holes), never on test data. Scored on the four Exp2 benchmark cells (same masks, same CSV columns as `evaluate_benchmark.py`).
- Basis cached at `revision/exp3_baselines/pca/pca_basis.npz` (K ≤ 700; 50 components explain 99.25% of the variance, 200 explain 99.87%). Results go to `revision/exp3_baselines/pca/results/{ref,a,b,c}/per_sample.csv`, with `tuning.csv` and `chosen.json` next to them.
- Fix: the previous commit removed `research/` from disk as well as from the index. Its 67 files were restored from `325fee9~1`. They are still gitignored.

## 2026-11-07: DFAUST in the same pipeline; research/ kept local
- New `config/dfaust.cfg`: the same three commands with `--config config/dfaust.cfg`. Test subject `50002` (random, seed 2026), patch + plane-cut holes only, 400 epochs. The config key `coma_dir` is now `data_dir`; the old name still works.
- `prepare_data.py` accepts the DFAUST download (`registrations_*.hdf5`, exported to `<work_dir>/meshes` every 6th frame) and the exported layout `<subject>_<motion>/<frame>.ply`. Without an official test list, the last `seen_test_fraction` (10%) of every sequence is held out as the seen-subject test set.
- The normalisation check is now exact: it replays the 80/20 shuffle of `process()` and compares the stored mean with the mean of that training part (COMA 0.00003 mm, DFAUST 0.0002 mm, i.e. float precision).
- Local DFAUST (`data/DFAUST_ds/train`, 3,487 meshes, 5 subjects × 14 motions): train + val 2,424, seen_subject 269 meshes (538 samples), unseen_subject 794 (1,588 samples). All leakage checks pass, and 1-epoch train + test ran end to end. The COMA split is unchanged (same fingerprint).
- `research/` is no longer tracked (kept on disk, gitignored). Public code no longer points into it: the `--data COMA/DFAUST` presets map to `config/coma.cfg` / `config/dfaust.cfg`. The research scripts keep the old mapping through `research/legacy_config.py`, and `test_full_model.bat` passes its config explicitly.
- `test.py` lists only the hole types that are present. `h5py` added to `requirements.txt`.

## 2026-11-07: Public repo: requirements, README, baselines kept local
- `Compattators/` (FaceCom, 3DGeoMeshNet baselines) is no longer tracked; it stays on disk and is in `.gitignore`.
- New `requirements.txt` listing only what the pipeline imports (PyTorch 2.6 cu124, PyG 2.6.1, numpy, scipy, trimesh, networkx, tqdm, tensorboard, Cython). `quad-mesh-simplify` is a separate `--no-build-isolation` install step because it compiles against numpy. `environment.yml` removed, so there is a single install path (conda create + pip).
- README rewritten as a standard project page (requirements, installation, data, quick start, config, evaluation protocol, outputs, structure). New `data/README.md` shows where to put COMA.

## 2026-11-07: Repository clean-up, three-command pipeline
- New entry points at the root, all driven by **`config/coma.cfg`**: `prepare_data.py` (split, leakage checks, processed cache, benchmark), `train.py`, `test.py` (all test cells + `summary.csv`). Everything generated goes to the config's `work_dir` (default `runs/coma_subject_split`).
- Default split = Seb's subject split: test subjects `FaceTalk_170913_03279_TA` and `FaceTalk_170915_00223_TA`, all 12 expressions in training, official COMA test frames removed from training. Optional `test_expressions` and `train_pair_fraction` (a random subset of training subject-expression pairs, with a minimum number of subjects per expression).
- `splits/coma_official_test.txt`: the 1,483 official test meshes as a file list. Neither a frame-number rule nor a position rule reproduces the official subset exactly (9–16 meshes differ), so the list is stored.
- `config/config.py`: optional `work_dir` (derives `dataset_dir`, `template_file`, `checkpoint_dir`, `train_list`); relative paths resolve from the repo root. `utils/completion_dataset.py`: `process()` reads an explicit `train_list` when given. Existing configs behave as before.
- `scripts/_revision/eval_official_test.py` → `scripts/evaluate_benchmark.py` (also reads `masks.npz`/`index.csv`).
- Moved everything not needed to run the model to `research/` (same folder depth, so the scripts still run): paper/ablation/figure/analysis scripts, `scripts/_revision/` → `research/revision/`, old configs → `research/configs/`, base auto-encoder (`scripts/train.py` → `research/train_autoencoder.py`). All imports and paths were updated.
- Removed: `Applications/`, `Mesh_completion/`, `err_cal/`, `runCMD.md`, smoke tests, one-off staging scripts (`stage_test_old`, `test_old_meshes`, `generate_gentle_test`, `regenerate_test_samples`, `run_rest.sh`, `test_nrm_scratch.bat`, `_build_drawio`). They are recoverable from the git tag `pre-cleanup`.

## 2026-11-07: Exp2 results
- Exp2 trained for 300 epochs (best-validation EMA) and was evaluated on all four cells with `test_exp2.bat`. Missing-region L2 in mm, single draw:

  | cell | n | scatter | patch | plane cut | all | vs ref |
  |---|---|---|---|---|---|---|
  | ref (seen/seen) | 3,135 | 0.319 | 2.074 | 2.642 | 1.678 | – |
  | a (unseen subject) | 2,013 | 0.378 | 2.775 | 3.486 | 2.213 | +32% |
  | b (unseen expression) | 1,428 | 0.367 | 2.299 | 2.783 | 1.816 | +8% |
  | c (both unseen) | 492 | 0.409 | 2.919 | 3.895 | 2.407 | +43% |

- R1, which saw all subjects and expressions, gives 1.679 on the same ref meshes, so the 30% smaller training set costs nothing on seen data. On the official frames of each cell, R1 gives a 1.757, b 1.728 and c 1.847 (n = 60). Those frames are not exactly the Exp2 frames, but roughly: an unseen subject costs about 0.45 mm (+26%), an unseen expression about 0.09 mm (+5%).
- Worst case: plane cuts on `mouth_extreme` for unseen subjects (5.10 mm). Test subject `170913_03279` is harder than `170915_00223` (patch 2.97 vs 2.61, plane cut 3.68 vs 3.32 in cell a).
- Output: `revision/exp2_subj_expr/results/{ref,a,b,c}/per_sample.csv`.

## 2026-11-04: Exp2 (subject, expression) split, data prepared
- Everything for Exp2 lives in `revision/exp2_subj_expr/` (see its README). `data/` and the official-split cache in `revision/data/` are untouched (checked: directory listing identical before and after).
- New `scripts/_revision/exp2_subj_expr/make_split.py`: holds out 2 subjects (random, seed 2026: `FaceTalk_170913_03279_TA`, `FaceTalk_170915_00223_TA`) and 2 expressions (`high_smile`, `mouth_extreme`) at once. It trains on 10 × 10 = 13,430 meshes (hard links in `raw_train/`, no copies), and one model gives four test cells: ref = seen/seen (official test frames, 1,045 meshes), a = unseen subject (671), b = unseen expression (476), c = both unseen (164). Each cell has a benchmark in the same format as `revision/benchmark` (3 masks per mesh, 5–40% holes).
- Leakage checks passed: 0 training files with a test subject/expression, 0 test files sharing an inode with a training file, 0 test meshes with the same vertices as a training mesh.
- New config `config/config_diffusion_exp2_subjexpr.cfg`. The processed cache was built with `process_official_split.py` (train 10,744 / val 2,686).
- New `scripts/_revision/exp2_subj_expr/check_processed.py`: all paths stay inside the Exp2 root, counts match, and the norm mean and template come from the Exp2 training set (0.05 mm from the raw_train mean; 2.97 mm from the official-split template).
- New `train_exp2.bat` (same settings as R1) and `test_exp2.bat` (evaluates all four cells). Output: `revision/exp2_subj_expr/checkpoints/` and `results/{ref,a,b,c}/`.

## 2026-11-04: Official test benchmark + evaluation
- **Exp R1 training finished.** The user stopped it at epoch 289/300 because validation had plateaued; the best validation loss was 0.02847 at epoch 283.
- New `scripts/_revision/build_test_benchmark.py`: a fixed benchmark on the official COMA test set. 1,483 meshes × {random_scatter, bfs_patch, plane_cut} = 4,449 samples, hole sizes uniform in 5–40%, seed 2026. Output: `revision/benchmark/official_test_masks.npz` and `official_test_index.csv`. All methods must use these masks.
- New `scripts/_revision/eval_official_test.py`: missing/overall L2 (mm) and normal error in the hole and on the seam (deg). Writes a per-sample CSV, can resume after an interruption, and summarises by mask type and hole size.
- New `scripts/_revision/test_full_model.bat`: runs R1 on the benchmark. Output: `revision/results/official_test/predict_x0_depthw_nrm/`.
- **R1 results** (4,449 samples, best-validation EMA, single draw). Missing-region L2 in mm:

  | | all | ≤15% | 15–25% | >25% |
  |---|---|---|---|---|
  | scatter | 0.324 | 0.318 | 0.317 | 0.334 |
  | patch | 2.125 | 1.400 | 2.429 | 2.884 |
  | plane cut | 2.651 | 2.079 | 2.708 | 2.991 |
  | **all** | **1.700** | 1.263 | 1.748 | 2.057 |

  Normals: 5.36° in the hole, 2.76° on the seam. The old paper test (20 meshes, 5–15% holes, leaky split) gave 0.290 / 1.596 / 2.004. The like-for-like ≤15% bin gives 0.318 / 1.400 / 2.079, so the results hold on the leak-free split.
- Fix: hole-size bins in `eval_official_test.py` now cover all samples (13 masks fell just outside 5–40%).
- New `scripts/_revision/export_examples.py`: exports 20 benchmark samples (7 scatter, 7 patch, 6 plane cut, spanning hole sizes), each as GT / partial / completed / error-coloured mesh / mask. Output: `revision/results/official_test/predict_x0_depthw_nrm/examples/`.
- Observation: the worst plane cuts are small ones (5.1% → 5.0 mm, 12.3% → 5.6 mm). These holes include the mesh's open lower border (neck rim), so they are extrapolation with no observed geometry on the far side. Plane cuts away from the border (19–33%) give 1.1–1.9 mm.

## 2026-11-03: Repository set up
- Initial commit of the code base: the 3DGeoMeshNet base model, the diffusion completion model, baselines, evaluation, ablation and figure scripts.

## 2026-11-01: Official COMA train/test split
- The official COMA test subset (`data/COMA_test_subset/gt`, 1,483 meshes) was found to be 100% duplicated in `data/train` (identical vertices). All 1,483 were moved to `data/_revision/removed_from_train/`. The training folder now has 18,978 meshes.
- `config/config.py`: new optional `train_dir` key.
- `utils/completion_dataset.py`: `process()` reads from `train_dir` when set.
- New `config/config_diffusion_revision.cfg`: dataset root `revision/data`, checkpoints `revision/checkpoints/diffusion`.
- New `scripts/_revision/process_official_split.py`: built the cache with train 15,182 / val 3,796 (seed 1).
- New `scripts/_revision/train_full_model.bat`. **Exp R1:** the full model (x0 + depth weight + normal loss 0.01, 300 epochs) retrained on the official split. Output: `revision/checkpoints/diffusion/predict_x0_depthw_nrm/`. Status: training.
