# Intra-household load forecasting experiment

Run from the repository root:

```powershell
python training/experiments/intra_household_load/run_experiment.py
```

The script creates `sqlite/source_runtime_intra_load.db` as a separate copy of
the established `source_runtime_training.db` load table and records the exact
train/test profile manifests in that new database. It refuses to replace an
existing experiment database unless `--overwrite-db` is passed. It reads the
bigtest2 feature Parquets and existing model files without modifying them.

## Experiment arms

- Existing global single-step and anchor models, without weekday features.
- Refit global single-step and seven anchor models on the documented bigtest2
  training profiles, with `day_of_week` and `is_weekend` added.
- Per-test-household single-step and anchor models, trained on all complete
  profiles for that household except the exact official test profiles.

The five held-out households and 100 test household-days come directly from the
existing bigtest2 test Parquets. Anchor offsets are 1, 2, 4, 8, 16, 32, and 64
quarter-hour steps. Rollout curves start at the first observed value of each
test day and compare horizons 1 through 95. Both the linear and anchored
recursive interpolation used by the project's anchored predictor are evaluated.

Results are timestamped under `results/`: profile-level rollout RMSE,
per-horizon RMSE curves, direct one-step RMSE, a method summary, and a JSON
manifest.

## Initial run (2026-11-28)

Five test households and 100 test profiles were evaluated. Direct one-step RMSE
was 0.3135 for the refit global weekday model and 0.2858 for the personalized
weekday models. Mean full-day rollout RMSE was 0.4415 vs. 0.3945 for those
single-step models. The global anchored recursive model scored 0.4463, while
the personalized anchored recursive model scored 0.3891. Thus personalization
shows a clearer gain than the single-step/anchor choice in this sample; within
each training regime the latter gap remains small.

These are exploratory results, not a causal estimate. The profile-level split
matches bigtest2, so personalized training can include dates later than a
held-out profile. The 100 test profiles also come from only five households.
Net cost is not evaluated in this first run.
