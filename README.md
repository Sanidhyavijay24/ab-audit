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

## Tests

```
pytest                      # quick tests
pytest -m data              # tests that need the real datasets
pytest -m "slow and data"   # simulation tests on the real datasets
```

## License

MIT for the code. The datasets keep their own licenses.
