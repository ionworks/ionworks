# ionworks.pipeline demo

This demo builds a half-cell OCP fitting configuration with `ionworks.pipeline`.

```bash
pip install ionworks

# 1. Generate synthetic data
python generate_synthetic_data.py

# 2. Build the config
python 01_generate_config.py
```

## What this demonstrates

- Material library access
- Parameter definitions with bounds
- Objective and pipeline construction
- JSON export for API submission
