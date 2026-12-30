# Technical indicator generation, cyclical intraday/day-of-week encoding, and Weka ARFF export.
# Author: Andres L. Suarez-Cetrulo

import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from talib import abstract

DEFAULT_WEKA_JAR = str(Path(__file__).resolve().parent.parent / "lib" / "weka-dev-3.7.12.jar")

INDICATORS = [
    "sma",
    "ema",
    "wma",
    "mom",
    "stoch",
    "macd",
    "rsi",
    "willr",
    "adosc",
    "cci",
    "adx",
    "aroon",
    "bbands",
    "obv",
    "trima",
    "roc",
    "rocr",
    "stochf",
    "medprice",
    "typprice",
    "wclprice",
    "atr",
    "macdfix",
    "mfi",
    "sar",
    "ppo",
]

# Optimal 18-indicator subset identified via grid search; omits volume features for ProteuS series.
BEST_INDICATOR_COLUMNS = [
    "rsi_10",
    "willr_10",
    "macd_macd",
    "cci_10",
    "mom_10",
    "stoch_slowk",
    "stoch_slowd",
    "sma_5",
    "sma_10",
    "wma_10",
    "ema_10",
    "trima_10",
    "adx_10",
    "bbands_upperband",
    "bbands_lowerband",
    "roc_10",
    "aroon_aroondown",
    "aroon_aroonup",
    "label",
]

BEST_AND_TIMES_COLUMNS = [
    *BEST_INDICATOR_COLUMNS[:-1],
    "cos_time",
    "cos_dow",
    "label",
]

FULLSET_COLUMNS = [
    "rsi_10",
    "willr_10",
    "macd_macd",
    "cci_10",
    "mom_10",
    "stoch_slowk",
    "stoch_slowd",
    "sma_5",
    "sma_10",
    "sma_20",
    "sma_30",
    "wma_5",
    "wma_10",
    "wma_20",
    "wma_30",
    "ema_5",
    "ema_10",
    "ema_20",
    "ema_30",
    "trima_5",
    "trima_10",
    "trima_20",
    "trima_30",
    "adx_10",
    "bbands_upperband",
    "bbands_middleband",
    "bbands_lowerband",
    "roc_10",
    "rocr_10",
    "stochf_fastd",
    "stochf_fastk",
    "aroon_aroondown",
    "aroon_aroonup",
    "medprice_10",
    "typprice_10",
    "wclprice_10",
    "atr_10",
    "macdfix_macd",
    "sar_10",
    "adosc_10",
    "obv_10",
    "mfi_10",
    "ppo_10",
    "volume",
    "volume_t-1",
    "volume_t-2",
    "volume_t-3",
    "volume_t-4",
    "close",
    "close_t-1",
    "close_t-2",
    "close_t-3",
    "close_t-4",
    "high",
    "high_t-1",
    "high_t-2",
    "high_t-3",
    "high_t-4",
    "open",
    "open_t-1",
    "open_t-2",
    "open_t-3",
    "open_t-4",
    "low",
    "low_t-1",
    "low_t-2",
    "low_t-3",
    "low_t-4",
    "cos_time",
    "sin_time",
    "cos_dow",
    "sin_dow",
    "label",
]


def get_fullpath(filename: str, base_dir: str = "data/raw/quantquote/minutes") -> str:
    return os.path.join(base_dir, filename)


def get_indicator(ind: str):
    return abstract.Function(ind)


def create_arff_file(
    filename: str,
    output: str | None = None,
    wekadev_libpath: str = DEFAULT_WEKA_JAR,
    java_mem: str = "-Xmx3074m",
) -> str:
    """Convert an indicator CSV file into a Weka/MOA ARFF file using CSVLoader."""
    # Weka CSVLoader emits '@attribute label numeric'; switch to '{0, 1}' for nominal MOA tasks.
    csv_stem = filename[:-4] if filename.endswith(".csv") else filename
    target_stem = (output[:-4] if output.endswith(".csv") else output) if output else csv_stem
    target_path = Path(target_stem)
    arff_target = str(target_path.with_name(target_path.name.removesuffix("_ind") + ".arff"))

    Path(os.path.dirname(arff_target) or ".").mkdir(parents=True, exist_ok=True)
    command = [
        "java",
        java_mem,
        "-classpath",
        wekadev_libpath,
        "weka.core.converters.CSVLoader",
        csv_stem + ".csv",
    ]
    with open(arff_target, "w", encoding="utf-8") as f:
        subprocess.run(command, stdout=f, check=True)
    return arff_target


def set_label(row) -> int:
    return 1 if row["close_t+1"] > row["close"] else 0


def compute_indicators_for_file(
    file: str,
    result_path: str,
    mode: str = "",
    export_arff: bool = True,
    arff_root: str | None = None,
    wekadev_libpath: str = DEFAULT_WEKA_JAR,
) -> pd.DataFrame:
    """Compute lagged prices, TA-Lib features, cyclical time features, and labels for one CSV."""
    parts = Path(file).parts
    level, period, base_filename = parts[-3], parts[-2], parts[-1]
    stem = base_filename[:-4] if base_filename.endswith(".csv") else base_filename
    result_filepath_processed = os.path.join(result_path, level, period, f"{stem}{mode}_ind.csv")

    df = pd.read_csv(file, sep=";")
    df = df.drop_duplicates(["datetime", "open", "high", "low", "close", "volume"]).copy()

    timeseries = ["close", "open", "high", "low"]
    if mode == "indicators_fullset":
        timeseries = ["close", "open", "high", "low", "volume"]

    for column in timeseries:
        for i in range(1, 5):
            df[f"{column}_t-{i}"] = df[column].shift(i)

    default_timerange = 10
    extra_timeranges = [
        default_timerange // 2,
        default_timerange,
        default_timerange * 2,
        default_timerange * 3,
    ]
    multi_window_inds = (
        ["ema", "sma", "wma", "trima"] if mode == "indicators_fullset" else ["ema", "sma", "trima"]
    )
    # Price-only modes skip volume-based indicators (ADOSC, OBV, MFI) for synthetic price streams.
    excluded_inds = [] if mode == "indicators_fullset" else ["adosc", "obv", "mfi"]

    for ind in INDICATORS:
        if ind not in excluded_inds:
            fn = get_indicator(ind)
            if ind in multi_window_inds:
                for timerange in extra_timeranges:
                    df[f"{ind}_{int(timerange)}"] = fn(df, timeperiod=timerange)
            elif ind not in ["bbands", "aroon", "stoch", "macd", "macdfix", "stochf"]:
                df[f"{ind}_{default_timerange}"] = fn(df, timeperiod=default_timerange)
            else:
                key_output = fn(df, timeperiod=default_timerange)
                for col_name in key_output.columns:
                    df[f"{ind}_{col_name}"] = key_output[col_name]

    df["close_t+1"] = df["close"].shift(-1)
    df["label"] = np.where(df["close_t+1"] > df["close"], 1, 0)
    df = df.dropna().copy()

    # Encode US regular session (09:30=34200s to 16:00=57600s, ignoring 2 early closes/yr) on S^1.
    start_market = 34200.0
    end_market = 57600.0
    dt_series = pd.to_datetime(df["datetime"])
    day_midnight = pd.to_datetime(df["datetime"].astype(str).str[:10])
    df["seconds"] = (dt_series - day_midnight).dt.total_seconds() - start_market
    seconds_trading_day = end_market - start_market
    df["sin_time"] = np.sin(2 * np.pi * df["seconds"] / seconds_trading_day)
    df["cos_time"] = np.cos(2 * np.pi * df["seconds"] / seconds_trading_day)

    df["dow"] = dt_series.dt.dayofweek
    df["sin_dow"] = np.sin(2 * np.pi * df["dow"] / 5)
    df["cos_dow"] = np.cos(2 * np.pi * df["dow"] / 5)

    if mode == "":
        columns_selected = BEST_INDICATOR_COLUMNS
    elif mode == "indicators_best_and_times":
        columns_selected = BEST_AND_TIMES_COLUMNS
    elif mode == "indicators_fullset":
        columns_selected = FULLSET_COLUMNS
    else:
        raise ValueError(f"Unsupported feature selection mode: '{mode}'")

    # Drop morning bars (up to ~35-45m lookback) whose windows overlap pre-market or prior-day data.
    df["datetime"] = dt_series
    df = df.set_index("datetime", drop=True)
    if "m-level" in level:
        df = df.between_time("10:05", "15:58").reset_index()

    output = pd.DataFrame(df, columns=columns_selected)
    Path(os.path.dirname(result_filepath_processed)).mkdir(parents=True, exist_ok=True)
    output.to_csv(result_filepath_processed, sep=",", encoding="utf-8", index=False)

    if export_arff:
        target_root = arff_root if arff_root is not None else result_path
        arff_output = os.path.join(
            target_root, level, period, os.path.basename(result_filepath_processed)
        )
        create_arff_file(
            result_filepath_processed,
            output=arff_output,
            wekadev_libpath=wekadev_libpath,
        )

    return output


def run_create_ti(
    manifest_paths: list[str] | None = None,
    result_path: str = "out",
    modes: list[str] | None = None,
    export_arff: bool = True,
    wekadev_libpath: str = DEFAULT_WEKA_JAR,
    period_filter: str | None = None,
    set_filter: str | None = None,
) -> list[str]:
    if manifest_paths is None:
        manifest_paths = [
            p
            for p in ("tmp/files_for_indicators_lvl-h.csv", "tmp/files_for_indicators_lvl-m.csv")
            if os.path.isfile(p)
        ]
    if not manifest_paths:
        raise FileNotFoundError(
            "No indicator manifest CSVs found in tmp/ (run src/select_mahab_series.py first)."
        )

    frames = [pd.read_csv(p) for p in manifest_paths]
    files_for_indicators = list(pd.concat(frames)["files"])
    active_modes = modes if modes is not None else [""]
    generated: list[str] = []

    for mode in active_modes:
        for file in files_for_indicators:
            parts = Path(file).parts
            level, period, setname = parts[-3], parts[-2], parts[-1]
            if period_filter is not None and period != period_filter:
                continue
            if set_filter is not None and set_filter not in setname:
                continue
            compute_indicators_for_file(
                file=file,
                result_path=result_path,
                mode=mode,
                export_arff=export_arff,
                wekadev_libpath=wekadev_libpath,
            )
            stem = setname[:-4] if setname.endswith(".csv") else setname
            generated.append(os.path.join(result_path, level, period, f"{stem}{mode}_ind.csv"))

    return generated


if __name__ == "__main__":
    run_create_ti()
