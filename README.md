# ab-audit

Audits the data of an A/B test and reports whether its result can be trusted, along with a
measured evaluation of how often each check catches known faults and how often it raises false
alarms.

Work in progress. Results, figures and the demo land in later phases.

## Setup

```
conda env create -f environment.yml
conda activate ab-audit
pip install -e ".[dev]"
```

## Data

The loaders download two public randomized datasets on first use and cache them in
`~/.cache/ab-audit` (override with `AB_AUDIT_DATA_DIR`). Neither dataset is stored in this repo.

- **Criteo Uplift v2.1**: Criteo's Hugging Face mirror, CC BY-NC-SA 4.0 (non-commercial).
- **Hillstrom email**: Kevin Hillstrom's MineThatData challenge file. The Womens E-Mail arm is
  compared with the No E-Mail arm.

### Known issue in the Criteo data

The released Criteo v2.1 file is not balanced across arms on its anonymized features: f3, f6
and f5 differ between treated and control by a standardized mean difference of 0.03 to 0.05,
far beyond chance with 14 million rows. The cause is not documented; one plausible reason is
that the file combines several tests run at different treatment ratios. The outcome
comparisons are unaffected, because every experiment resampled from Criteo estimates the
difference between its two pools. The checks that use covariates are affected, so on Criteo
the balance check and CUPED are evaluated on A/A experiments (both arms drawn from the
control pool), and their clean-experiment results come from Hillstrom only.

## Tests

```
pytest                      # quick tests
pytest -m data              # tests that need the real datasets
pytest -m "slow and data"   # simulation tests on the real datasets
```

## License

MIT for the code. The datasets keep their own licenses.
