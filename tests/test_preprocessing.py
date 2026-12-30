"""Unit and integration tests across the 6 intraday preprocessing scripts."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
WEKA_JAR = REPO_ROOT / "lib" / "weka-dev-3.7.12.jar"
TRADING_DATES_CSV = REPO_ROOT / "trading_dates_Q11998_to_Q32021.csv"


def _load_src_module(module_filename: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, SRC_DIR / module_filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_java() -> bool:
    if shutil.which("java") is None:
        return False
    proc = subprocess.run(["java", "-version"], capture_output=True, check=False)
    return proc.returncode == 0


def _write_synthetic_second_order(base_dir: Path, dates: list[str], symbol: str = "spy") -> None:
    """Write deterministic QuantQuote second-level CSVs (10000x scaled prices, intentional gaps)."""
    rng = np.random.default_rng(42)
    order_dir = base_dir / "242321_csv"
    price = 200.0

    for d_str in dates:
        day_folder = order_dir / d_str.replace("-", "")
        day_folder.mkdir(parents=True, exist_ok=True)
        # Cover 08:25 to 16:25 at 15-second steps, skipping every 11th bar to exercise gap filling.
        start_ms = (8 * 3600 + 25 * 60) * 1000
        end_ms = (16 * 3600 + 25 * 60) * 1000
        rows = []
        for idx, ms in enumerate(range(start_ms, end_ms + 1, 15_000)):
            if idx % 11 == 5:
                continue
            step = float(rng.normal(0.0, 0.08))
            close_p = price if idx % 7 == 0 else max(50.0, round(price + step, 4))
            open_p = price
            high_p = max(open_p, close_p) + 0.02
            low_p = min(open_p, close_p) - 0.02
            vol = int(100 + (idx % 20) * 15)
            rows.append(
                [
                    ms,
                    round(open_p * 10000),
                    round(high_p * 10000),
                    round(low_p * 10000),
                    round(close_p * 10000),
                    vol,
                    0,
                ]
            )
            price = close_p

        df = pd.DataFrame(rows)
        df.to_csv(day_folder / f"{symbol}.csv", header=False, index=False)


def _write_synthetic_minute_order(
    base_dir: Path,
    dates: list[str],
    symbol: str = "spy",
    include_midnight_bars: bool = False,
) -> None:
    """Write deterministic QuantQuote minute-level CSVs (HHMM timestamps, unscaled float prices)."""
    rng = np.random.default_rng(123)
    order_dir = base_dir / "order_530886"
    price = 310.0
    minutes = [
        *([0, 5, 30] if include_midnight_bars else []),
        *range(9 * 60, 16 * 60 + 10),
    ]

    for d_str in dates:
        ymd_int = int(d_str.replace("-", ""))
        day_folder = order_dir / str(ymd_int)
        day_folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for idx, minute_of_day in enumerate(minutes):
            if idx % 17 == 8:
                continue
            hhmm = (minute_of_day // 60) * 100 + (minute_of_day % 60)
            step = float(rng.normal(0.0, 0.12))
            close_p = round(price + step, 4)
            open_p = price
            high_p = round(max(open_p, close_p) + 0.05, 4)
            low_p = round(min(open_p, close_p) - 0.05, 4)
            rows.append([ymd_int, hhmm, open_p, high_p, low_p, close_p, 500 + idx, 0, 0.0, 0.0])
            price = close_p

        df = pd.DataFrame(rows)
        df.to_csv(day_folder / f"table_{symbol}.csv", header=False, index=False)


def test_date_helpers_and_indicators():
    raw1 = _load_src_module("1_rawdata_processing.py", "raw1")

    assert raw1.get_dates_month(2014, 12) == ("2014-12-01", "2014-12-31")
    assert raw1.get_dates_month(2020, 2) == ("2020-02-01", "2020-02-29")
    assert raw1.get_dates_quarter(2018, 1) == ("2018-01-01", "2018-03-31")
    assert raw1.get_dates_quarter(2018, 4) == ("2018-10-01", "2018-12-31")
    assert raw1.get_datediff("2014-12-01", "2014-12-31") == 31

    indicators = raw1.define_indicators()
    assert len(indicators) == 26
    assert {"sma", "ema", "wma", "trima", "macd", "rsi", "bbands", "ppo"}.issubset(indicators)


def test_rawdata_processing_end_to_end_and_merge_arff(tmp_path: Path):
    raw1 = _load_src_module("1_rawdata_processing.py", "raw1_e2e")
    test2 = _load_src_module("2_testing.py", "test2_e2e")
    merge3 = _load_src_module("3_merge_periods_and_create_arff.py", "merge3_e2e")

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "output"
    trading_days = ["2014-12-01", "2014-12-02", "2014-12-03", "2015-01-02"]
    _write_synthetic_second_order(data_dir, trading_days, symbol="spy")
    _write_synthetic_second_order(data_dir, trading_days, symbol="qqq")

    cfg = {
        "data_path": str(data_dir),
        "output_path": str(out_dir),
        "zipfile_path": str(data_dir),
        "src_subdirectory": "242321_csv",
        "input_file_extension": ".csv",
        "uncompress": False,
        "dev_period": True,
        "efts": [0, 1],
        "levels": ["1min", "30s"],
        "years": [2014],
    }
    cfg_path = tmp_path / "config.yaml"
    with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
        full_yaml = yaml.safe_load(f.read())
    full_yaml.update(cfg)
    full_yaml["merging"]["eft"] = "S&P500"
    full_yaml["merging"]["level"] = "1min"
    full_yaml["merging"]["start"] = "2014-12-01"
    full_yaml["merging"]["end"] = "2014-12-31"
    full_yaml["merging"]["output_subname"] = "devset"
    full_yaml["merging"]["src_path"] = str(out_dir / "analysis" / "quantquote")
    full_yaml["merging"]["export_csv"] = True
    full_yaml["merging"]["export_arff"] = _has_java()
    full_yaml["merging"]["wekadev_libpath"] = str(WEKA_JAR)
    full_yaml["merging"]["efts"] = ["S&P500"]
    full_yaml["merging"]["levels"] = ["1min"]
    full_yaml["merging"]["periods"] = {"devset": ["2014-12-01", "2014-12-31"]}
    full_yaml["merging"]["compare_efts"] = ["NASDAQ"]
    full_yaml["merging"]["compare_against"] = ["30s"]

    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(full_yaml, f)

    raw1.compute(str(cfg_path))

    spy_1min_dir = out_dir / "analysis" / "quantquote" / "1min-level" / "S&P500"
    ind_gz = spy_1min_dir / "S&P500_(2014-12-01_to_2014-12-31)_indicators.csv.gz"
    prep_gz = spy_1min_dir / "S&P500_[2014-12-01_to_2015-01-01].csv.gz"
    tests_txt = spy_1min_dir / "Tests_EFT1min-level_[2014-12-01-2014-12-31].txt"
    dist_txt = spy_1min_dir / "Class_distribution_EFTSPY_1min-level_[2014-12-01-2014-12-31].txt"
    prices_pdf = spy_1min_dir / "prices_SPY_lvl1min_2014.pdf"
    volume_pdf = spy_1min_dir / "volume_SPY_lvl1min_2014.pdf"

    for artifact in (ind_gz, prep_gz, tests_txt, dist_txt, prices_pdf, volume_pdf):
        assert artifact.is_file(), f"Missing expected output {artifact}"

    ind_df = pd.read_csv(ind_gz, sep=";")
    assert len(ind_df.columns) == 73
    assert {"sma_5", "wma_5", "ema_5", "trima_5", "macd_macd", "binary_label", "label"}.issubset(
        ind_df.columns
    )
    assert set(ind_df["binary_label"].unique()).issubset({0, 1})
    assert set(ind_df["label"].dropna().unique()).issubset({-1.0, 0.0, 1.0})

    # Verify cross-ETF and cross-frequency validation script passes without errors.
    test2.run_tests(str(cfg_path))

    # Verify period merger exports CSV.GZ and Weka ARFF (when Java is installed).
    merged_df = merge3.merge(str(cfg_path))
    merged_gz = spy_1min_dir / "S&P500_devset_1min-level.csv.gz"
    assert merged_gz.is_file()
    assert len(merged_df) > 0
    assert list(merged_df.columns) == full_yaml["merging"]["columns"]
    assert not merged_df.iloc[:-1].isna().any().any()

    if _has_java():
        arff_path = spy_1min_dir / "S&P500_devset_1min-level.arff"
        assert arff_path.is_file()
        arff_text = arff_path.read_text(encoding="utf-8")
        assert "@relation S&P500_devset_1min-level" in arff_text
        assert "@attribute rsi_10 numeric" in arff_text
        assert "@data" in arff_text


def test_rawdata_processing_new_minute_modes(tmp_path: Path):
    raw_new = _load_src_module("1_rawdata_processing_new.py", "raw_new_test")

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "output"
    _write_synthetic_minute_order(
        data_dir, ["2014-12-01", "2014-12-02"], symbol="spy", include_midnight_bars=True
    )

    with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f.read())

    cfg.update(
        {
            "data_path": str(data_dir),
            "output_path": str(out_dir),
            "src_subdirectory": "order_530886",
            "dev_period": True,
            "efts": [0],
            "levels": {"order_530886": ["5min", "1min"]},
            "options": {"resample_from_close": True, "fill_missing_values_mode": 1},
        }
    )
    cfg_path = tmp_path / "config_new.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    raw_new.compute(str(cfg_path))
    no_missing = (
        out_dir
        / "analysis"
        / "quantquote"
        / "5min-level"
        / "S&P500"
        / "S&P500_[2014-12-01_to_2015-01-01]_no_missing_data.csv.gz"
    )
    assert no_missing.is_file()
    df_mode1 = pd.read_csv(no_missing, sep=";")
    assert list(df_mode1.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "datetime",
        "gap",
        "timestamp",
    ]
    assert not df_mode1.isna().any().any()

    # Exercise fill_missing_values_mode == 0 (drop missing bars, '_with_missing_data' suffix).
    cfg["options"] = {"resample_from_close": False, "fill_missing_values_mode": 0}
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    raw_new.compute(str(cfg_path))
    with_missing = (
        out_dir
        / "analysis"
        / "quantquote"
        / "1min-level"
        / "S&P500"
        / "S&P500_[2014-12-01_to_2015-01-01]_with_missing_data.csv.gz"
    )
    assert with_missing.is_file()


def test_mahalanobis_selection_and_create_ti(tmp_path: Path):
    mahab = _load_src_module("select_mahab_series.py", "mahab_test")
    create_ti = _load_src_module("create_ti.py", "create_ti_test")

    # Build 3 yearly preprocessed files (2018=mah, 2019=dev, 2020=train) on real NYSE trading dates.
    quant_dir = tmp_path / "quantquote" / "5min-level" / "S&P500"
    quant_dir.mkdir(parents=True, exist_ok=True)

    trading_dates = pd.read_csv(TRADING_DATES_CSV)["trading_dates"].astype(str)
    iso_dates = trading_dates.apply(lambda x: f"{x[6:10]}-{x[3:5]}-{x[:2]}")

    for year, pattern_mode in [("2018", "mixed"), ("2019", "up"), ("2020", "down")]:
        yr_days = list(iso_dates[iso_dates.str.startswith(year)][:10])
        rows = []
        price = 250.0
        for d_idx, day in enumerate(yr_days):
            times = pd.date_range(f"{day} 09:30:00", f"{day} 16:00:00", freq="5min")
            for t_idx, ts in enumerate(times):
                if pattern_mode == "mixed":
                    if d_idx < 2:
                        # Lateral oscillatory regime with high volatility (State 1).
                        delta = 0.65 if t_idx % 2 == 0 else -0.65
                    elif d_idx < 4:
                        # Sustained downward regime (State 2).
                        delta = -0.25
                    else:
                        # Sustained upward regime (State 3).
                        delta = 0.28
                elif pattern_mode == "up":
                    delta = 0.12 if t_idx % 3 != 0 else -0.08
                else:
                    delta = -0.10 if t_idx % 3 != 0 else 0.09
                close_p = max(40.0, round(price + delta, 4))
                open_p = price
                high_p = round(max(open_p, close_p) + 0.08, 4)
                low_p = round(min(open_p, close_p) - 0.08, 4)
                rows.append(
                    {
                        "open": open_p,
                        "high": high_p,
                        "low": low_p,
                        "close": close_p,
                        "volume": float(1000 + t_idx * 10),
                        "datetime": str(ts),
                        "gap": 0.0,
                        "timestamp": int(ts.value // 10**9),
                    }
                )
                price = close_p

        pd.DataFrame(rows).to_csv(
            quant_dir / f"S&P500_[{year}-01-01_to_{year}-12-31]_no_missing_data.csv",
            sep=";",
            index=False,
        )

    seeds_out = tmp_path / "seeds_out"
    custom_cfg = {
        **mahab.config,
        "years_to_explore": ["2020"],
        "desired_length": 45,
        "desired_abs_mean_tresh": 0.05,
        "path": str(tmp_path / "quantquote"),
        "output_path": str(seeds_out),
        "lvl_str": "m",
        "resample": True,
        "trading_dates_path": str(TRADING_DATES_CSV),
    }

    _files_dict, file_list = mahab.compute_minutes(custom_cfg)
    assert len(file_list) == 5
    for expected_name in (
        "spy_devset.csv",
        "spy_train.csv",
        "spy_mahalanobis_state_1.csv",
        "spy_mahalanobis_state_2.csv",
        "spy_mahalanobis_state_3.csv",
    ):
        assert (seeds_out / "5min-level" / "1" / expected_name).is_file()

    manifest = tmp_path / "files_for_indicators_lvl-m.csv"
    pd.DataFrame({"files": file_list}).to_csv(manifest)

    # Use a directory containing '_ind' to guard against path-substring replacement regressions.
    ti_out = tmp_path / "ti_indicators_out"
    generated = create_ti.run_create_ti(
        manifest_paths=[str(manifest)],
        result_path=str(ti_out),
        modes=["", "indicators_best_and_times", "indicators_fullset"],
        export_arff=_has_java(),
        wekadev_libpath=str(WEKA_JAR),
    )
    assert len(generated) == 15

    best_df = pd.read_csv(ti_out / "5min-level" / "1" / "spy_train_ind.csv")
    times_df = pd.read_csv(
        ti_out / "5min-level" / "1" / "spy_trainindicators_best_and_times_ind.csv"
    )
    full_df = pd.read_csv(ti_out / "5min-level" / "1" / "spy_trainindicators_fullset_ind.csv")

    assert list(best_df.columns) == create_ti.BEST_INDICATOR_COLUMNS
    assert list(times_df.columns) == create_ti.BEST_AND_TIMES_COLUMNS
    assert list(full_df.columns) == create_ti.FULLSET_COLUMNS
    assert not full_df.isna().any().any()
    assert ((times_df["cos_time"] >= -1.0) & (times_df["cos_time"] <= 1.0)).all()

    if _has_java():
        arff_file = ti_out / "5min-level" / "1" / "spy_train.arff"
        assert arff_file.is_file()
        assert "@attribute macd_macd numeric" in arff_file.read_text(encoding="utf-8")


def test_coarse_15min_30min_features_and_split_level(tmp_path: Path):
    raw1 = _load_src_module("1_rawdata_processing.py", "raw1_coarse")
    test2 = _load_src_module("2_testing.py", "test2_coarse")
    merge3 = _load_src_module("3_merge_periods_and_create_arff.py", "merge3_coarse")

    assert test2.split_level("15min", list(test2.EQUIVALENCE.keys())) == ["15", "min"]
    assert test2.split_level("30s", list(test2.EQUIVALENCE.keys())) == ["30", "s"]
    assert test2.split_level("1h", list(test2.EQUIVALENCE.keys())) == ["1", "h"]

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "output"
    days = [
        "2014-12-01",
        "2014-12-02",
        "2014-12-03",
        "2014-12-04",
        "2014-12-05",
        "2015-01-02",
    ]
    _write_synthetic_second_order(data_dir, days, symbol="spy")

    with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f.read())

    cfg.update(
        {
            "data_path": str(data_dir),
            "output_path": str(out_dir),
            "src_subdirectory": "242321_csv",
            "uncompress": False,
            "dev_period": True,
            "efts": [0],
            "levels": ["30min", "15min"],
            "years": [2014],
        }
    )
    cfg["merging"].update(
        {
            "eft": "S&P500",
            "level": "30min",
            "start": "2014-12-01",
            "end": "2014-12-31",
            "output_subname": "devset",
            "src_path": str(out_dir / "analysis" / "quantquote"),
            "export_csv": True,
            "export_arff": False,
            "efts": ["S&P500"],
            "levels": ["30min"],
            "periods": {"devset": ["2014-12-01", "2014-12-31"]},
            "compare_efts": [],
            "compare_against": ["15min"],
        }
    )
    cfg_path = tmp_path / "config_coarse.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    raw1.compute(str(cfg_path))
    test2.run_tests(str(cfg_path))
    merged_30m = merge3.merge(str(cfg_path))
    assert list(merged_30m.columns) == cfg["merging"]["columns30min"]
    assert "macd_macd" not in merged_30m.columns
    assert "sma_20" not in merged_30m.columns

    cfg["merging"]["level"] = "15min"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    merged_15m = merge3.merge(str(cfg_path))
    assert list(merged_15m.columns) == cfg["merging"]["columns15min"]
    assert "sma_20" in merged_15m.columns
    assert "sma_30" not in merged_15m.columns


def test_2_testing_detects_missing_values():
    test2 = _load_src_module("2_testing.py", "test2_unit")
    clean = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, np.nan]})
    # Last-row NaN is ignored because t+1 lookahead is absent at the 16:00 close.
    test2.any_nulls(clean, clean)

    dirty = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
    with pytest.raises(AssertionError):
        test2.any_nulls(clean, dirty)
