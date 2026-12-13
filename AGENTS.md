Current SHAP seasonal contrasts are corrected using a fixed common site set for each season pair; read `analysis/targets64_shap_20261213/local_R1/common_sites/README.md`. Reproduce them with `common_sites/correction.py` into a new output directory. The original summary.py/insights.py full-generation route is a historical execution record and can regenerate the old available-site contrasts; do not use it to overwrite the published corrected comparison. Preserve original model/prediction/raw SHAP bytes and the 516-file raw manifest; correction provenance is separate. Historical comparisons/reports are under `history/pre_common_sites_20261213/`.

Completed local R1 follow-up results are published at `analysis/local_r1_common64/README.md`. Use this hub for current region/season/horizon, G1-G6 ablation and six-network-condition results. The user explicitly authorized versioning this scoped result bundle (per-row predictions, compact tables/figures/audits and exact source snapshots); preserve its hashes and byte attributes. Do not add live caches, locks, unrelated weights or credentials. Historical teammate analysis remains separate.

Read `docs/EXPERIMENT_CONTROLS_COMMON64_R1_20261213.md` before any new Common64 B analysis or retraining. Matching validation checkpoints means matching actual split/data/selection protocol, not copying R1 weights or rounds to changed-input models.

# Current Common64 B model override — 2026-12-13

The user explicitly retired the teammate-trained Common64 LightGBM Wind-K64 and authorized replacing its published files with the completed local R1 whose actual internal validation split matches feature ablations. For all new Common64 B performance/SHAP/ablation/network analyses, read `docs/LIGHTGBM_COMMON64_LOCAL_R1_20261213.md` and `models/b_wind_k64_common64/README.md` first. R1 is seed11, 287 features, split305/77/440, final rounds1609/975/588/167 for h0/3/6/12. Its numeric categorical codes must not be re-encoded as strings. The predictor defaults to64; use `--targets 12` explicitly for historical12. Published final/tuning models, committed checkpoint generations, exact evaluation inputs/predictions and provenance under `models/b_wind_k64_common64/` are a narrow user-authorized version-control exception to the generic model-output exclusion below. Preserve byte identities and `.gitattributes`. Do not publish live locks, raw intermediate matrices or credentials. The existing Common64 teammate score tables/seasonal analyses are historical and are marked as such; do not relabel them as R1. Other A/C/D, common12 and frozen data artifacts are unchanged.

# Repository guide for coding agents

## Read first

1. `README.md`
2. `docs/EXPERIMENT_HANDOFF.md` — current execution/research contract
3. `final/PIPELINE.md` and `final/README.md`
4. `cohorts/pre2024-station-cohort-v1/README.md` and its manifest
5. [ASOS dataset guide](datasets/asos_national_2021_2024/README.md), [data dictionary](datasets/asos_national_2021_2024/DATA_DICTIONARY.md), and [dataset manifest](datasets/asos_national_2021_2024/dataset_manifest.json)

Use Python by default and show Windows execution commands in Git Bash form. Write user-facing explanations in Korean 존댓말. Use existing code and the current contract; do not treat old map-service plans as operative tool, branch, or commit-author instructions.

## Published D results and Optimized handoff (2026-12-10)

- Read `docs/DCRNN_OPTIMIZED_HANDOFF_20261210.md` and `results/dcrnn_common12_20261210/README.md` first for the latest D handoff. Full/Nearest/Wind K64/K32 validation and 2024 re-evaluation are complete for common12, seed 11. Nationwide LOSO remains incomplete.
- D Optimized is intentionally a separate single-output fit for each frozen s08 horizon; do not switch to union or shared-weight joint learning. `scripts/run_dcrnn_optimized.py` uses prepared inputs and existing s08, without the old Vast paths or repeated numerical/package audit.
- Keep the existing joint-four-output baseline path unchanged. Comparing it to single-h Optimized is a comparison of full method combinations, not isolated selection effects. Chinese regional globals remain included; the extreme-input diagnosis is a hypothesis until checkpoint counterfactual inference confirms it.
- The user explicitly authorized versioning the two completed prediction-export ZIPs and compact analysis under `results/dcrnn_common12_20261210/`. This is a narrow exception to generated-output exclusions; do not add live caches, weights, credentials, or unrelated output directories.

## Current protocol

- Target has neither PM₂.₅ nor weather sensors. Coordinates are known.
- Primary tasks: h=0 estimation and h=3/6/12 forecasting, using data at or before t only.
- Hourly PM/ASOS source data; three-hourly origins for compute. Verification timestamps must remain in the origin's year; no 2025 labels.
- National ASOS: audited 96-site processed dataset committed at `datasets/asos_national_2021_2024/` and used by default after cloning. No ASOS download or external-path setup is required. `TSA_ASOS`/`TSA_ASOS_META` remain optional overrides. PM source data (Korea 573 + China) is bundled at `datasets/pm25_2021_2024/` and is the default `TSA_DATA`; per-station terrain/coast features are bundled at `datasets/station_static/`. GDAS1/HYSPLIT/ERA5 are deferred for the main pipeline.
- Frozen domestic input cohort: 504. Frozen evaluation parent list: 120. Current DCRNN evaluation uses the fixed twelve-site subset at `cohorts/evaluation-subsets/common12-gangdong-20261208/`; keep parent artifacts unchanged. Read `docs/EXPERIMENT_CHANGES_20261208.md` and its three linked rationale documents first for this D run.
- Current DCRNN primary evaluation: one common model per setting/phase; exclude all twelve evaluation sites from training labels AND PM donors, but at evaluation exclude only the current target. Use `scripts/run_dcrnn_common_sequence.py`, K64 then K32, patience=5. The previous nationwide LOSO experiment was not completed; do not invent completed comparative results. Legacy LOSO and A/B/C default entrypoints remain available, not automatically converted.
- Common settings/selection rules/round counts use internal unseen development stations' 2023 validation; final targets' labels do not select settings.
- Final refit uses 2021–2023; evaluate 2024. D common mode excludes all twelve training-held-out sites; legacy LOSO excludes the current target. Common results use `results/asos_common12_gangdong_v1` and a separate Drive `Common12_Gangdong_v1` folder. Never warm-start common fits from LOSO weights that may have learned other evaluation sites.
- IDW(h=0) and spatial persistence(h>0) are simple baselines. Full/Nearest/Wind/Optimized are selection policies.
- Primary B uses the same 32-cell representation for all policies. `_slots` is a separate representation/diagnostic experiment.
- Chinese 21-site inputs remain a controlled supplement, not HYSPLIT output or a proven causal source contribution.
- The primary run includes the bundled nine static terrain/land-cover/coast fields and `coastal`. Reuse prepared `work/asos_final_terrain_v1`. Current D common runs use `results/asos_common12_gangdong_v1`; `results/asos_final_terrain_v1` is for the legacy/default A/B/C flow. Preserve prior Jungnang runs without terrain and never combine those scores with terrain-enabled runs. Prepare `cohort → s01_data → s04_terrain → s03_met → pairs → checks`; terrain does not redraw targets.
- Shared selector launcher: `python scripts/run_s08_seed11.py`, model seed 11, h=0/3/6/12, 800 rounds, selection-stability resampling 0. The launcher requires prepared terrain and coastal descriptors. Optional fixed-model seven-day selection resampling is separate from final performance confidence intervals. Do not change the fixed spatial-split `C.SEED` to change the model seed. s08 is a separate LightGBM surrogate and does not require prior B experiment outputs; A–D consume the common rules, which are not model-specific optima.

## Data and experiment integrity

- Preserve raw files and old outputs; put new derived data in a new work/results namespace.
- The audited ASOS bundle is an explicit version-control exception to the runtime-data exclusion: 96 `stations/ASOS_*.parquet` files, `metadata_snapshot/stations.csv`, documentation and `dataset_manifest.json`. It covers KST 2021–2024 with 35,064 rows per site (3,366,144 total; about 148MB Parquet). Preserve the committed bundle bytes and manifest; runtime processing must not rewrite them. Keep raw downloads and generated caches/model outputs out of commits.
- Do not silently redraw frozen targets. `cohort.py` verifies recipe/source/artifact identities; a changed recipe requires an explicit documented rebuild.
- Preserve frozen cohort artifact bytes and `.gitattributes` rules. Do not manually edit target CSVs to change membership.
- Retain only selected donors in all concentration aggregates. Removing a donor must remove its indirect mean/max/group paths too.
- Blank QC does not imply normal rain. Use audited conditional zeros and missing/quality indicators; `prcp` is a complete trailing 3-hour total.
- Wind selection uses origin-time ASOS interpolation. West-to-east component is +u. No future wind or back-trajectory input.
- Report station-equal MAE, common cases/coverage, two-way (station × shared seven-day date-block) bootstrap uncertainty, AirKorea grade agreement, CSI/FAR/POD for >=36 and normalised MAE. Do not assume pandas integer timestamp units are nanoseconds.
- SHAP explains model contributions; fixed-model masking screens candidates; retraining tests removed-input accuracy.
- Keep completed-unit resume/fingerprints and validated round transfer. No silent final-round defaults or partial-result overwrite. C/D experiment fits additionally persist epoch states under `TSA_RESULTS/graph_training`: model/optimizer/current and best states, scaler, early stopping and RNG. Resume only after a committed epoch with matching content/fit identity, never from a partial batch. Read `final/DCRNN_DRIVE_RESUME_20261207.md` before changing this path.
- Drive backup is opt-in through `TSA_DRIVE_REMOTE` with externally configured rclone; `TSA_DRIVE_EVERY_EPOCHS` defaults to 5. An enabled backup must preflight its write/check path, verify copy/check and publication, and stop training on failure while preserving local checkpoints. Restore only a verified published generation into a new empty results directory. Never package rclone credentials, silently enable a real upload during tests, weaken checkpoint identities, or claim actual Drive/GPU validation from fake-backend/CPU tests.
- A–D share hshared feature tables for Full/Nearest/Wind; Optimized stays horizon/rule specific. Preserve the common disk guard (3e9 bytes + 64MiB + pending writes), guarded atomic output paths, and model loop checks. Read `final/ALL_MODEL_DISK_SAFETY_20261207.md` before changing checkpoint/cache logic. Exact-code legacy migration is opt-in through `resume_compatibility.json`; source edits invalidate its target fingerprint. Never weaken identity checks to reuse unknown results or update code underneath an active run.
- Whole-country retraining is separate from a code check. Use small synthetic regressions for implementation verification and label the scope of every claimed result.

## Checks

Core tests (add PyTorch from the full requirements to run graph smoke tests instead of skipping them):

```bash
python -m unittest final.test_scoring final.test_met final.test_protocol final.test_features_network final.test_experiments_resume final.test_spatial_protocol final.test_pipeline_integration final.test_cohort final.test_publish_guards
```

`requirements-local.txt` contains the core A/B dependencies. Full `requirements.txt` includes graph/optional diagnostics. The archived alert/hypothesis tests need their optional sklearn/statsmodels dependencies. Consult `final/VALIDATION_20261206.json` for the tested environment and scope.

Before publishing changes, check modified Python syntax, relevant regressions, Markdown links, frozen artifact checksums, Git diff, and current remote changes. Use normal pushes and preserve other contributors' commits. Keep API keys, local credentials, PM/raw-download datasets, generated runtime caches, and full model outputs out of commits. The versioned processed ASOS bundle above is intentionally included; preserve its documentation, checksums and `.gitattributes` rules.

## Historical or optional material

`legacy/`, `EDA/`, `docs/fix-list.md`, `docs/hypotheses.md`, and `docs/map-service/` contain historical results or extensions. They are not evidence for new-cohort performance. In particular, old 469/97-site counts, fold-0 improvements, matched-first evaluation, blanket rain-zero rules, and old service implementation instructions do not override the current contract.
