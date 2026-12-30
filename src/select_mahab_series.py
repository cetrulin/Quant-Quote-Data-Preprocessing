# Selection of Mahalanobis pretraining regimes (lateral, downward, upward) and train/dev splits.
# Author: Andres L. Suarez-Cetrulo

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_TRADING_DATES_FILE = str(
    Path(__file__).resolve().parent.parent / "trading_dates_Q11998_to_Q32021.csv"
)

config: dict[str, Any] = {
    "symbol": "spy",
    "symbol_name": "S&P500",
    "category": {"unespecified": ["spy"]},
    "extension": ".csv",
    "separator": ";",
    "desired_length": 550,  # Rolling return window length for Mahalanobis regime selection
    "pattern": "_no_missing_data",  # Suffix written by 1_rawdata_processing_new after gap filling
    "cols": ["open", "high", "low", "close", "volume", "datetime", "gap", "timestamp"],
    "names_per_set": {
        "dev": "devset",
        "train": "train",
        "mah": "mahalanobis_state",
    },
    "years_to_explore": [
        "2001",
        "2002",
        "2003",
        "2004",
        "2005",
        "2006",
        "2007",
        "2008",
        "2009",
        "2010",
        "2011",
        "2012",
        "2013",
        "2014",
        "2015",
        "2016",
        "2017",
        "2018",
        "2019",
        "2020",
    ],
    "output_path": "output/tmp/spy_seeds_minutes",
    "name": "spy-minutes",
    "lvl_str": "m",
    "desired_abs_mean_tresh": 1,
    "path": "output/analysis/quantquote/",
    "resample": True,
    "ms_field": "timestamp",
    "dt_field": "datetime",
    "desired_abs_min_tresh": 0.00000000000001,
    "allowed_outliers_pct": 0.01,
    "prefix": "",
    "trading_dates_path": DEFAULT_TRADING_DATES_FILE,
}


def _load_trading_dates(cfg: dict[str, Any] | None = None) -> pd.Series:
    dates_path = (cfg or {}).get("trading_dates_path", DEFAULT_TRADING_DATES_FILE)
    trading_dates = pd.read_csv(dates_path)
    # Convert dd/MM/yyyy calendar entries to YYYY-MM-DD strings.
    return trading_dates["trading_dates"].astype(str).apply(lambda x: f"{x[6:10]}-{x[3:5]}-{x[:2]}")


def read_file(filename: str, cfg: dict[str, Any] | None = None) -> pd.DataFrame | None:
    active_cfg = cfg if cfg is not None else config
    filepath = os.path.join(
        active_cfg["path"],
        filename,
        active_cfg["prefix"] + active_cfg["symbol"] + active_cfg["extension"],
    )
    if os.path.isfile(filepath):
        print(f"Reading {filename}")
        return pd.read_csv(filepath, names=active_cfg["cols"])
    return None


def get_pretraining_states(
    mahabset_df: pd.DataFrame, config: dict[str, Any]
) -> dict[int, pd.DataFrame]:
    """Extract three pretraining regimes (lateral high-volatility, negative, positive)."""
    mahabset_df = remove_non_trading_hours_minimised(df=mahabset_df, cfg=config).copy()

    log_ret = False
    if log_ret:
        mahabset_df["close_returns"] = np.log(mahabset_df["close"] / mahabset_df["close"].shift(1))
    else:
        mahabset_df["close_returns"] = mahabset_df["close"] / mahabset_df["close"].shift(1) - 1

    mahabset_df = mahabset_df.dropna().copy()
    window = config["desired_length"]
    sma_col = f"SMA_{window}"
    mahabset_df[sma_col] = mahabset_df["close_returns"].rolling(window=window).mean()
    mahabset_df[f"{sma_col}_abs"] = mahabset_df[sma_col].abs()
    mahabset_df["roll_std"] = mahabset_df["close_returns"].rolling(window=window).std()
    mahabset_df["SMA_start_date"] = mahabset_df[config["dt_field"]].shift(window)
    mahabset_df["SMA_start_ms"] = mahabset_df[config["ms_field"]].shift(window)

    len_with_nans = len(mahabset_df)
    mahabset_df = mahabset_df.set_index(config["dt_field"], drop=False).dropna().copy()
    assert (len_with_nans - len(mahabset_df)) == window, "Unexpected NaNs in rolling window"

    states_dict: dict[int, pd.DataFrame] = {}
    for state_id in range(1, 4):
        selected_df = identify_state(config, mahabset_df, sma_col, state_id=state_id)
        for _, rw in selected_df.iterrows():
            mah_state = mahabset_df[
                mahabset_df["SMA_start_date"].between(rw["SMA_start_date"], rw[config["dt_field"]])
            ]
            # Keep only slices with at least 35 rows so downstream TA-Lib windows remain valid.
            if len(mah_state) >= 35:
                states_dict[state_id] = mah_state.sort_index(ascending=True).copy()

    assert len(states_dict) == 3, f"Expected 3 Mahalanobis states, got: {list(states_dict.keys())}"
    return states_dict


def identify_state(
    config: dict[str, Any], mahabset_df: pd.DataFrame, sma_col: str, state_id: int
) -> pd.DataFrame:
    """Identify candidate end-of-window rows for Mahalanobis state 1, 2, or 3."""
    if state_id == 1:
        # State 1 (sideways): top-35 roll_std windows within |SMA| <= thresh (0 return = dead gap).
        selected_df = mahabset_df[mahabset_df[f"{sma_col}_abs"] <= config["desired_abs_mean_tresh"]]
        top_std = list(selected_df["roll_std"].nlargest(35))
        return selected_df[selected_df["roll_std"].isin(top_std)]
    if state_id == 2:
        # State 2 (downward): skip illiquid zero-return spans, then pick the 20 lowest return SMAs.
        selected_df = mahabset_df[mahabset_df[f"{sma_col}_abs"] >= config["desired_abs_min_tresh"]]
        lowest_sma = list(selected_df[sma_col].nsmallest(20))
        return selected_df[selected_df[sma_col].isin(lowest_sma)]
    if state_id == 3:
        # State 3 (upward): select the 20 highest positive rolling return windows.
        highest_sma = list(mahabset_df[sma_col].nlargest(20))
        return mahabset_df[mahabset_df[sma_col].isin(highest_sma)]
    raise ValueError(f"Unsupported Mahalanobis state_id: {state_id}")


def remove_non_trading_hours_minimised(
    df: pd.DataFrame, cfg: dict[str, Any] | None = None
) -> pd.DataFrame:
    trading_dates = _load_trading_dates(cfg)
    df = df.copy()
    df.index = pd.to_datetime(df["datetime"])
    # Keep regular US session bars (09:31-15:59); the two annual 13:00 early closes are not split.
    df = df.between_time("09:31", "15:59")
    return df[df.index.astype(str).str[:10].isin(trading_dates)]


def remove_non_trading_hours(
    df: pd.DataFrame, config: dict[str, Any], level: str | None = None
) -> pd.DataFrame:
    trading_dates = _load_trading_dates(config)
    df = df.copy()
    df.index = pd.to_datetime(df["datetime"])
    df = df.drop(
        columns=["date", "time", "datetime", "splits", "earnings", "dividends"],
        errors="ignore",
    ).sort_index(ascending=True)

    if config["resample"] and level is not None:
        ohlc_dict = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
        df = df.resample(level.split("-")[0]).agg(ohlc_dict)

    # Keep regular US session bars (09:31-15:59); the two annual 13:00 early closes are not split.
    df = df.between_time("09:31", "15:59")
    df = df[df.index.astype(str).str[:10].isin(trading_dates)].copy()

    if config["resample"]:
        df["volume"] = df["volume"].fillna(0)
        df["close"] = df["close"].ffill()
        df["open"] = df["open"].fillna(df["close"])
        df["low"] = df["low"].fillna(df["close"])
        df["high"] = df["high"].fillna(df["close"])

    return df


def parse_and_save(
    file_dict: dict[str, str],
    level: str,
    period_id: int,
    setid: str,
    setname: str,
    config: dict[str, Any],
    all_files: list[str],
) -> list[str]:
    file_path = file_dict[setid]
    out_dir = os.path.join(config["output_path"], level, str(period_id))
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    if setid == "mah":
        states_dict = get_pretraining_states(
            mahabset_df=pd.read_csv(file_path, sep=config["separator"]),
            config=config,
        )
        for k, state_df in states_dict.items():
            state_filepath = os.path.join(out_dir, f"{config['symbol']}_{setname}_{k}.csv")
            cleaned = remove_non_trading_hours(df=state_df, config=config, level=level)
            assert len(cleaned) >= 35, "Mahalanobis set too small (must be >= 35 rows)"
            cleaned.to_csv(state_filepath, sep=";")
            all_files.append(state_filepath)
    else:
        set_filepath = os.path.join(out_dir, f"{config['symbol']}_{setname}.csv")
        df = remove_non_trading_hours(
            df=pd.read_csv(file_path, sep=config["separator"]),
            config=config,
            level=level,
        )
        assert len(df) >= 35, "Dataset split too small (must be >= 35 rows)"
        df.to_csv(set_filepath, sep=";")
        all_files.append(set_filepath)
    return all_files


def compute(
    files: dict[str, Any],
    periods: tuple[str, str, str],
    period_id: int,
    files_for_indicators: list[str],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Discover matching period files per frequency folder and write train/dev/Mahalanobis sets."""
    period, mahab_period, dev_period = periods
    files[period] = {}

    for level in sorted(os.listdir(config["path"])):
        files[period][level] = {}
        if config["lvl_str"] in level and "." not in level:
            lvl_path = os.path.join(config["path"], level, config["symbol_name"])
            if not os.path.isdir(lvl_path):
                continue
            for file in sorted(os.listdir(lvl_path)):
                if ".csv" in file and config["pattern"] in file:
                    full_file = os.path.join(lvl_path, file)
                    if mahab_period in file:
                        files[period][level]["mah"] = full_file
                    if dev_period in file:
                        files[period][level]["dev"] = full_file
                    if period in file:
                        files[period][level]["train"] = full_file

            Path(os.path.join(config["output_path"], level, str(period_id))).mkdir(
                parents=True, exist_ok=True
            )
            for setid, setname in config["names_per_set"].items():
                files_for_indicators = parse_and_save(
                    file_dict=files[period][level],
                    level=level,
                    period_id=period_id,
                    setid=setid,
                    setname=setname,
                    config=config,
                    all_files=files_for_indicators,
                )

    return files, files_for_indicators


def compute_seconds(
    cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    # Second-level streams roll quarterly windows: (q-2 = Mahalanobis, q-1 = dev, q = train).
    active_cfg = cfg if cfg is not None else config
    mahab_m = "07"
    dev_m = "10"
    first = True
    period_id = 1
    files: dict[str, Any] = {}
    files_for_indicators: list[str] = []
    period = ""
    dev_period = ""

    for yr in active_cfg["years_to_explore"]:
        for q_month in ["01", "04", "07", "10"]:
            if not first:
                mahab_period = dev_period
                dev_period = period
            else:
                mahab_period = f"{int(yr) - 1}-{mahab_m}"
                dev_period = f"{int(yr) - 1}-{dev_m}"
                first = False
            period = f"{yr}-{q_month}"

            files, files_for_indicators = compute(
                files=files,
                periods=(period, mahab_period, dev_period),
                period_id=period_id,
                files_for_indicators=files_for_indicators,
                config=active_cfg,
            )
            period_id += 1
    return files, files_for_indicators


def compute_minutes(
    cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    # Minute/hour streams roll yearly windows: (year-2 = Mahalanobis, year-1 = dev, year = train).
    active_cfg = cfg if cfg is not None else config
    files: dict[str, Any] = {}
    files_for_indicators: list[str] = []
    period_id = 1

    for yr in active_cfg["years_to_explore"]:
        period = str(yr)
        dev_period = str(int(yr) - 1)
        mahab_period = str(int(yr) - 2)
        files[period] = {}

        files, files_for_indicators = compute(
            files=files,
            periods=(period, mahab_period, dev_period),
            period_id=period_id,
            files_for_indicators=files_for_indicators,
            config=active_cfg,
        )
        period_id += 1
    return files, files_for_indicators


compute_func = {
    "s": compute_seconds,
    "m": compute_minutes,
    "h": compute_minutes,
}

if __name__ == "__main__":
    all_files_dict, file_list = compute_func[config["lvl_str"]]()
    Path("tmp").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"files": file_list}).to_csv(
        f"tmp/files_for_indicators_lvl-{config['lvl_str']}.csv"
    )
