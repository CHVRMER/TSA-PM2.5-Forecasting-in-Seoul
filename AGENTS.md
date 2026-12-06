# Repository guide for coding agents

## Read first

1. `README.md`
2. `docs/EXPERIMENT_HANDOFF.md` — current execution/research contract
3. `final/PIPELINE.md` and `final/README.md`
4. `cohorts/pre2024-station-cohort-v1/README.md` and its manifest

Use Python by default and show Windows execution commands in Git Bash form. Write user-facing explanations in Korean 존댓말. Use existing code and the current contract; do not treat old map-service plans as operative tool, branch, or commit-author instructions.

## Current protocol

- Target has neither PM₂.₅ nor weather sensors. Coordinates are known.
- Primary tasks: h=0 estimation and h=3/6/12 forecasting, using data at or before t only.
- Hourly PM/ASOS source data; three-hourly origins for compute. Verification timestamps must remain in the origin's year; no 2025 labels.
- National ASOS: audited 96-site processed dataset. GDAS1/HYSPLIT/ERA5 are deferred for the main pipeline.
- Frozen domestic input cohort: 504. Frozen evaluation locations: 120, selected from pre-2024 information.
- Primary evaluation: LOSO, not simultaneous removal of all 120 targets or spatial-block 5-fold.
- Common settings/selection rules/round counts use internal unseen development stations' 2023 validation; final targets' labels do not select settings.
- Final refit uses 2021–2023, with the current outer target excluded in all years; evaluate 2024.
- IDW(h=0) and spatial persistence(h>0) are simple baselines. Full/Nearest/Wind/Optimized are selection policies.
- Primary B uses the same 32-cell representation for all policies. `_slots` is a separate representation/diagnostic experiment.
- Chinese 21-site inputs remain a controlled supplement, not HYSPLIT output or a proven causal source contribution.

## Data and experiment integrity

- Preserve raw files and old outputs; put new derived data in a new work/results namespace.
- Do not silently redraw frozen targets. `cohort.py` verifies recipe/source/artifact identities; a changed recipe requires an explicit documented rebuild.
- Preserve frozen cohort artifact bytes and `.gitattributes` rules. Do not manually edit target CSVs to change membership.
- Retain only selected donors in all concentration aggregates. Removing a donor must remove its indirect mean/max/group paths too.
- Blank QC does not imply normal rain. Use audited conditional zeros and missing/quality indicators; `prcp` is a complete trailing 3-hour total.
- Wind selection uses origin-time ASOS interpolation. West-to-east component is +u. No future wind or back-trajectory input.
- Report station-equal MAE, common cases/coverage, shared seven-day date-block uncertainty. Do not assume pandas integer timestamp units are nanoseconds.
- SHAP explains model contributions; fixed-model masking screens candidates; retraining tests removed-input accuracy.
- Keep completed-unit resume/fingerprints and validated round transfer. No silent final-round defaults or partial-result overwrite.
- Whole-country retraining is separate from a code check. Use small synthetic regressions for implementation verification and label the scope of every claimed result.

## Checks

Core tests (add PyTorch from the full requirements to run graph smoke tests instead of skipping them):

```bash
python -m unittest final.test_scoring final.test_met final.test_protocol final.test_features_network final.test_experiments_resume final.test_spatial_protocol final.test_pipeline_integration final.test_cohort final.test_publish_guards
```

`requirements-local.txt` contains the core A/B dependencies. Full `requirements.txt` includes graph/optional diagnostics. The archived alert/hypothesis tests need their optional sklearn/statsmodels dependencies. Consult `final/VALIDATION_20261206.json` for the tested environment and scope.

Before publishing changes, check modified Python syntax, relevant regressions, Markdown links, frozen artifact checksums, Git diff, and current remote changes. Use normal pushes and preserve other contributors' commits. Keep API keys, local credentials, runtime datasets, and full model outputs out of commits.

## Historical or optional material

`legacy/`, `EDA/`, `docs/fix-list.md`, `docs/hypotheses.md`, and `docs/map-service/` contain historical results or extensions. They are not evidence for new-cohort performance. In particular, old 469/97-site counts, fold-0 improvements, matched-first evaluation, blanket rain-zero rules, and old service implementation instructions do not override the current contract.
