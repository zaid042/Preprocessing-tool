# Preprocessing-tool

Local-first data preprocessing toolkit for data science and ML.
Preprocessing-tool helps you clean and prepare tabular data without sending it anywhere. Load a CSV, Excel or Parquet file, profile it, fix missing values, duplicates, outliers and data types, then encode and scale features. Every step is recorded in a pipeline you can save and reuse on new data. Use it as a Python library or through the local Streamlit app.

## Features

- **Private**: no uploads, no accounts, no telemetry
- **Offline**: works without internet after installation
- **Reproducible**: step log with save/load pipelines
- **Simple**: pandas DataFrame in, pandas DataFrame out

## Installation

```bash
git clone https://github.com/zaid042/Preprocessing-tool.git
cd Preprocessing-tool

pip install -e .
```
## v0.1 scope
- [X] Load CSV / Excel / Parquet
- [X] Data profiling
- [X] Missing values
- [X] Duplicates removal
- [ ] type fixes
- [ ] Outliers
- [ ] Encoding
- [ ] Scaling
- [ ] Pipeline with step log and save/load
- [ ] Streamlit app (runs locally)

## Roadmap (after v0.1)
- KNN imputation
- Text and image helpers
- Docker image