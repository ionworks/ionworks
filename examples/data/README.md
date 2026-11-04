# Examples

This directory contains scripts to generate synthetic battery data using
[PyBaMM](https://pybamm.org/) and process and visualize it using `ionworks.data`.

## Prerequisites

```bash
pip install ionworks
```

## Generate data

Generate a full RPT (Reference Performance Test) dataset that chains cycling,
HPPT, and GITT blocks (repeated twice):

```bash
python examples/data/generate.py
```

**Output:** `examples/data/data/full_rpt/data.csv`

The generated CSV contains columns for time, current, voltage, temperature,
step number, and cycle number.

## Plot data

Once data has been generated, plot the full RPT data coloured by step type:

```bash
python examples/data/process_and_plot_data.py
```

This script demonstrates:

- `iw.data.read.measurement_details` -- read a CSV into a time series and a
  per-step summary
- `iw.data.steps.annotate` -- copy step-level columns (e.g. "Step type") onto
  the time-series rows for colour-coded plotting
