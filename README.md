# Quant-Quote-Data-Preprocessing

[![CI](https://github.com/cetrulin/Quant-Quote-Data-Preprocessing/actions/workflows/ci.yml/badge.svg)](https://github.com/cetrulin/Quant-Quote-Data-Preprocessing/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Data preparation, gap-handling, technical-indicator engineering, Mahalanobis regime-state selection, and Weka/MOA ARFF export pipeline for high-frequency intraday financial time series.

This pipeline prepares multi-frequency ETF streams (from 1-second to 1-hour bars) for online classification under market regime shifts in the doctoral dissertation *Adaptive Algorithms For Classification On High-Frequency Data Streams: Application To Finance* (Universidad Carlos III de Madrid, 2022) and companion studies on **RCARF**, **ProteuS**, and **GroCH**.

## Pipeline Overview

- [`src/1_rawdata_processing.py`](src/1_rawdata_processing.py): ingests daily second-level QuantQuote CSV files (`YYYYMMDD/<symbol>.csv`), scales raw integer quotes, resamples to target frequencies, fills missing bars, computes 26 TA-Lib technical indicators plus 4 lagged OHLCV steps, assigns next-bar directional labels (`binary_label` and ternary `label`), runs intraday completeness checks, and writes gzipped CSVs and summary plots. Used directly in *Entropy* (2019).
- [`src/1_rawdata_processing_new.py`](src/1_rawdata_processing_new.py): extends raw ingestion to support both second-level orders (`242321_csv`) and minute/hour orders (`order_530886`, `table_<symbol>.csv` with `HHMM` timestamps), configurable close-only OHLC resampling (`resample_from_close`), and three gap-handling modes (`fill_missing_values_mode`: `0`, `1`, `2`), writing `*_no_missing_data.csv.gz` or `*_with_missing_data.csv.gz`.
- [`src/2_testing.py`](src/2_testing.py): runs cross-ETF and cross-frequency consistency checks (row counts, timestamp subset inclusion, warm-up null checks, and gap ratios) across processed `*_indicators.csv.gz` periods.
- [`src/3_merge_periods_and_create_arff.py`](src/3_merge_periods_and_create_arff.py): concatenates period indicator files across a configured date range, trims per-day warm-up rows (`rows_per_day_to_remove`) to prevent overnight indicator leakage, and exports `.csv.gz` and Weka/MOA `.arff` streams using the bundled [`lib/weka-dev-3.7.12.jar`](lib/weka-dev-3.7.12.jar).
- [`src/select_mahab_series.py`](src/select_mahab_series.py): filters regular US trading sessions (`09:31` to `15:59` across [`trading_dates_Q11998_to_Q32021.csv`](trading_dates_Q11998_to_Q32021.csv)) and extracts three historical Mahalanobis pretraining regimes (`mahalanobis_state_1..3` for lateral high-volatility, downward, and upward return windows) alongside `devset` and `train` splits.
- [`src/create_ti.py`](src/create_ti.py): computes lagged OHLC features, TA-Lib indicators, cyclical time-of-day (`sin_time`, `cos_time`) and day-of-week (`sin_dow`, `cos_dow`) encodings, trims minute-level morning indicator warm-up (`10:05` to `15:58`), and exports `*_ind.csv` and `.arff` files.

## Requirements

- **Python 3.10+**
- **TA-Lib** Python package (`TA-Lib>=0.4.32`; binary wheels on PyPI bundle the underlying C library on Linux, macOS, and Windows)
- **Java 11+** (optional, required only when exporting `.arff` files via `lib/weka-dev-3.7.12.jar`)

Install runtime dependencies:

```bash
pip install -r requirements.txt
```

For development (linter and test suite):

```bash
pip install -e ".[dev]"
```

## Input Data Format and Licensing Note

Raw market quotes from QuantQuote are commercial datasets whose provider license does not permit redistribution in this repository. Supply your own intraday CSVs under `data/<order>/<YYYYMMDD>/` matching either of the two headerless schemas configured in [`config.yaml`](config.yaml):

- **Second-level schema (`242321_csv`, `<symbol>.csv`)**: `milliseconds,open,high,low,close,volume,suspicious` where `milliseconds` is milliseconds from midnight (`34200000` for `09:30:00`) and raw prices are scaled by `10000`.
- **Minute-level schema (`order_530886`, `table_<symbol>.csv`)**: `date,milliseconds,open,high,low,close,volume,suspicious,Dividends,Extrapolation` where the second column stores `HHMM` integers (`930` for `09:30`, `1600` for `16:00`) and prices are unscaled floats.

## Usage

1. Adjust `data_path`, `output_path`, `src_subdirectory`, `efts`, `levels`, `years`, and `merging` settings in [`config.yaml`](config.yaml).
2. Run raw ingestion and indicator generation:

```bash
python src/1_rawdata_processing.py
# or for multi-order resampled series without indicators:
python src/1_rawdata_processing_new.py
```

3. Validate processed periods and merge into MOA/Weka ARFF streams:

```bash
python src/2_testing.py
python src/3_merge_periods_and_create_arff.py
```

4. Extract Mahalanobis pretraining states and build indicator sets:

```bash
python src/select_mahab_series.py
python src/create_ti.py
```

## Tests and Linting

Run Ruff lint/format checks and the `pytest` regression suite with Poe the Poet:

```bash
poe lint
poe test
```

Or directly:

```bash
ruff check src tests && ruff format --check src tests
pytest
```

## Related Repositories and Releases

- Pre-release [`v0.1.0-proteus`](https://github.com/cetrulin/Quant-Quote-Data-Preprocessing/releases/tag/v0.1.0-proteus) preserves the unmodified 2019-2022 scripts paired with the [ProteuS PhD thesis archive (`v0.1.0-archive`)](https://github.com/cetrulin/regime-switching-series-generator/releases/tag/v0.1.0-archive) and [ProteuS generator (`v1.0.0` / `v1.1.0`)](https://github.com/cetrulin/regime-switching-series-generator).
- Companion classifiers consuming these ARFF streams: [RCARF](https://github.com/cetrulin/RCARF) and [GroCH (`groch-moa`)](https://github.com/cetrulin/groch-moa).

## Citation

If you use this preprocessing pipeline in your research, please cite:

- Andres L. Suarez-Cetrulo. *Adaptive Algorithms For Classification On High-Frequency Data Streams: Application To Finance*. PhD Thesis, Universidad Carlos III de Madrid, 2022. Handle: [https://hdl.handle.net/10016/35821](https://hdl.handle.net/10016/35821).
- Andres L. Suarez-Cetrulo, Alejandro Cervantes, David Quintana. *Incremental Market Behavior Classification in Presence of Recurring Concepts*. *Entropy*, 21(1), 25, 2019. DOI: [10.3390/e21010025](https://doi.org/10.3390/e21010025).
- Andres L. Suarez-Cetrulo, Alejandro Cervantes, David Quintana. *ProteuS: A Generative Approach for Simulating Concept Drift in Financial Markets*. arXiv:2509.11844, 2025. DOI: [10.48550/arXiv.2509.11844](https://arxiv.org/abs/2509.11844).

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.
