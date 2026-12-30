# Intraday data preparation and TA-Lib feature generation for financial streams.
# Author: Andres L. Suarez-Cetrulo

import datetime
import logging
import os
import subprocess
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import yaml
from talib import abstract

if os.environ.get("DISPLAY", "") == "":
    mpl.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger()
logger.setLevel(logging.DEBUG)


def define_indicators():
    # Build dictionary of 26 TA-Lib technical indicator functions via the abstract API.
    indicator = {
        "sma": abstract.Function("sma"),  # Simple Moving Average
        "ema": abstract.Function("ema"),  # Exponential Moving Average
        "wma": abstract.Function("wma"),  # Weighted Moving Average
        "mom": abstract.Function("mom"),  # Momentum
        "stoch": abstract.Function("stoch"),  # Stochastic slow (K and D)
        "macd": abstract.Function("macd"),  # Moving Average Convergence/Divergence
        "rsi": abstract.Function("rsi"),  # Relative Strength Index
        "willr": abstract.Function("willr"),  # Williams' %R
        "adosc": abstract.Function("adosc"),  # Chaikin A/D Oscillator
        "cci": abstract.Function("cci"),  # Commodity Channel Index
        "adx": abstract.Function("adx"),  # Average Directional Movement Index
        "aroon": abstract.Function("aroon"),  # Aroon up/down
        "bbands": abstract.Function("bbands"),  # Bollinger Bands
        "obv": abstract.Function("obv"),  # On-Balance Volume
        "trima": abstract.Function("trima"),  # Triangular Moving Average
        "roc": abstract.Function("roc"),  # Rate of Change (%)
        "rocr": abstract.Function("rocr"),  # Rate of Change Ratio (price / prev_price)
        "stochf": abstract.Function("stochf"),  # Stochastic fast (K and D)
        "medprice": abstract.Function("medprice"),  # Median Price
        "typprice": abstract.Function("typprice"),  # Typical Price
        "wclprice": abstract.Function("wclprice"),  # Weighted Close Price
        "atr": abstract.Function("atr"),  # Average True Range
        "macdfix": abstract.Function("macdfix"),  # MACD fixed 12/26
        "mfi": abstract.Function("mfi"),  # Money Flow Index
        "sar": abstract.Function("sar"),  # Parabolic SAR
        "ppo": abstract.Function("ppo"),  # Percentage Price Oscillator
    }
    return indicator


def uncompress_src(path):
    archive = os.path.join(path, "data_2014-2018.tar.gz")
    try:
        byteoutput = subprocess.check_output(["tar", "-xzf", archive])
        return byteoutput.decode("UTF-8").rstrip()
    except subprocess.CalledProcessError as e:
        print("Error uncompressing archive:\n", e.output)
        return None


def move_file(file, destination):
    try:
        byteoutput = subprocess.check_output(["mv", file, destination])
        return byteoutput.decode("UTF-8").rstrip()
    except subprocess.CalledProcessError as e:
        print("Error moving file:\n", e.output)
        return None


def get_datediff(start, end):
    """Return integer number of days spanning [start 00:00:00, end 23:59:59]."""
    d1 = datetime.datetime.strptime(start.replace("-", ":") + ":00:00:00", "%Y:%m:%d:%H:%M:%S")
    d2 = datetime.datetime.strptime(end.replace("-", ":") + ":23:59:59", "%Y:%m:%d:%H:%M:%S")
    return int(round((d2 - d1).total_seconds() / 3600 / 24, 0))


def get_dates_month(year, month):
    """Return (start_date, end_date) ISO strings for a calendar month."""
    year = int(year)
    month = int(month)
    d1 = datetime.datetime(year, month, 1).date()
    if month == 12:
        d2 = datetime.datetime(year, month, 31).date()
    else:
        d2 = (datetime.datetime(year, month + 1, 1) + datetime.timedelta(days=-1)).date()
    return str(d1), str(d2)


def get_dates_quarter(year, quarter):
    """Return (start_date, end_date) ISO strings for a calendar quarter (1..4)."""
    year = int(year)
    quarter = int(quarter)
    d1 = datetime.datetime(year, 3 * quarter - 2, 1).date()
    if quarter == 4:
        d2 = datetime.datetime(year, 3 * quarter, 31).date()
    else:
        d2 = (datetime.datetime(year, 3 * quarter + 1, 1) + datetime.timedelta(days=-1)).date()
    return str(d1), str(d2)


def run_tests_minutes(df, result_path, level, start_date, end_date):
    # US regular session spans 6.5 hours (09:30-16:00 ET) across ~251-252 trading days/year.
    os.makedirs(result_path, exist_ok=True)
    report_file = os.path.join(result_path, f"Tests_EFT{level}-level_[{start_date}-{end_date}].txt")
    in_range = df[(df["datetime"] > start_date) & (df["datetime"] <= end_date + " 23:59:59")]

    number_market_minutes = 6.5 * (60**2)
    minutes_of_market = len(in_range["datetime"].dt.date.unique()) * number_market_minutes
    total_seconds = len(in_range.between_time("09:30", "16:00"))
    test1 = minutes_of_market < total_seconds

    # Resampling inserts NaN rows for missing bars within market hours so gap runs can be tallied.
    ohlc_dict = {"close": "last", "high": "max", "low": "min", "open": "first", "volume": "sum"}
    test = df.resample(level).agg(ohlc_dict)
    test = test[(test.index > start_date) & (test.index <= end_date + " 23:59:59")].copy()
    list_of_days = df["datetime"].dt.date.unique()
    test["datetime"] = test.index.date
    test = test[test["datetime"].isin(list_of_days)].between_time("09:30", "16:00")
    consecutive_gaps = (
        test["close"]
        .isna()
        .astype(int)
        .groupby(test["close"].notna().astype(int).cumsum())
        .sum()
        .sort_values(ascending=False)
    )
    check = test[test["open"].isna()]
    test2 = len(check) == 0

    original_plus_gaps = total_seconds + len(check)
    resampled = len(test) * 60
    test3 = original_plus_gaps == resampled

    dup_counts = df.groupby(["timestamp"]).count()["high"]
    test4 = len(dup_counts[dup_counts > 1]) == 0

    with open(report_file, "w", encoding="utf-8") as file:
        logging.warning("TEST 1: " + str(test1) + " - The amount of records is correct?\n")
        file.write("TEST 1: " + str(test1) + " - The amount of records is correct?")
        logging.warning(
            "Approx mins of market should be: "
            + str(minutes_of_market)
            + " and actual number is: "
            + str(total_seconds)
        )
        file.write(
            "Approx mins of market should be: "
            + str(minutes_of_market)
            + " and actual number is: "
            + str(total_seconds)
            + "\n"
        )
        logging.info("TO-DO: Improve this test to be more accurate")
        file.write("TO-DO: Improve this test to be more acccurate.\n")

        logging.warning(
            "TEST 2: "
            + str(test2)
            + " - Is the dataset complete? (no gaps at minute level).  "
            + str(len(check))
            + " gaps."
        )
        file.write(
            "TEST 2: "
            + str(test2)
            + " - Is the dataset complete? (no gaps at minute level).  "
            + str(len(check))
            + " gaps.\n"
        )
        logging.warning(
            "The max number of consecutive gaps at this level and this period is: "
            + str(consecutive_gaps.max())
            + " gaps.\n"
        )
        sample_hdr = (
            "A sample of the distribution of these consecutive gaps, "
            "sorted by descending order is: \n"
        )
        logging.warning(sample_hdr)
        logging.warning(consecutive_gaps[:25])
        file.write(
            "The max number of consecutive gaps at this level and this period is: "
            + str(consecutive_gaps.max())
            + " gaps.\n"
        )
        file.write(sample_hdr)
        file.write(str(consecutive_gaps[:25]))

        t3_msg = (
            f"TEST 3: {test3} - Are the resampled (at second level) and the original "
            "dataset of the same size? (so # rows is ok)"
        )
        logging.warning(t3_msg)
        file.write(t3_msg + "\n")
        gap_msg = (
            f"original_plus_gaps is:{original_plus_gaps} and resampled is: {resampled}. "
            "If resampled is greater, it means gaps at second level "
            "(that may not be material at minute level)."
        )
        logging.info(gap_msg)
        file.write(gap_msg + "\n")

        logging.warning("TEST 4: " + str(test4) + " - Is the dataset free from any duplicates?")
        file.write("TEST 4: " + str(test4) + " - Is the dataset free from any duplicates?\n")

        days_msg = (
            "TEST 5: Number of market days (it should be an average of 251 market days "
            f"a year +/-1 normally). # days is:{len(list_of_days)}\n"
        )
        print(days_msg)
        file.write(days_msg)

        logging.info("")
        logging.info("If any test fails, run quality checks.")
        file.write("If any test fails, run quality checks.\n")


def run_tests_seconds(df, result_path, level, start_date, end_date):
    # Validate second-level completeness, consecutive missing seconds, and duplicate timestamps.
    os.makedirs(result_path, exist_ok=True)
    report_file = os.path.join(result_path, f"Tests_EFT{level}-level_[{start_date}-{end_date}].txt")
    in_range = df[(df["datetime"] > start_date) & (df["datetime"] <= end_date + " 23:59:59")]

    number_market_minutes = 6.5 * (60**2)
    minutes_of_market = len(in_range["datetime"].dt.date.unique()) * number_market_minutes
    total_seconds = len(in_range.between_time("09:30", "16:00"))
    test1 = minutes_of_market < total_seconds

    ohlc_dict = {"close": "last", "high": "max", "low": "min", "open": "first", "volume": "sum"}
    test = df.resample("1s").agg(ohlc_dict)
    test = test[(test.index > start_date) & (test.index <= end_date + " 23:59:59")].copy()
    list_of_days = df["datetime"].dt.date.unique()
    test["datetime"] = test.index.date
    test = test[test["datetime"].isin(list_of_days)].between_time("09:30", "16:00")
    consecutive_gaps = (
        test["close"]
        .isna()
        .astype(int)
        .groupby(test["close"].notna().astype(int).cumsum())
        .sum()
        .sort_values(ascending=False)
    )
    check = test[test["open"].isna()]
    test2 = len(check) == 0

    original_plus_gaps = total_seconds + len(check)
    resampled = len(test) * 60
    test3 = original_plus_gaps == resampled

    dup_counts = df.groupby(["timestamp"]).count()["high"]
    test4 = len(dup_counts[dup_counts > 1]) == 0

    with open(report_file, "w", encoding="utf-8") as file:
        logging.warning("TEST 1: " + str(test1) + " - The amount of records is correct?")
        logging.warning(
            "Approx mins of market should be: "
            + str(minutes_of_market)
            + " and actual number is: "
            + str(total_seconds)
        )
        logging.info("TO-DO: Improve this test to be more accurate")
        file.write("TEST 1: " + str(test1) + " - The amount of records is correct?")
        file.write(
            "Approx mins of market should be: "
            + str(minutes_of_market)
            + " and actual number is: "
            + str(total_seconds)
            + "\n"
        )
        file.write("TO-DO: Improve this test to be more acccurate.\n")

        logging.warning(
            "TEST 2: "
            + str(test2)
            + " - Is the dataset complete? (no gaps at minute level).  "
            + str(len(check))
            + " gaps."
        )
        file.write(
            "TEST 2: "
            + str(test2)
            + " - Is the dataset complete? (no gaps at minute level).  "
            + str(len(check))
            + " gaps.\n"
        )
        logging.warning(
            "The max number of consecutive gaps at this level and this period is: "
            + str(consecutive_gaps.max())
            + " gaps.\n"
        )
        sample_hdr = (
            "A sample of the distribution of these consecutive gaps, "
            "sorted by descending order is: \n"
        )
        logging.warning(sample_hdr)
        logging.warning(consecutive_gaps[:25])
        file.write(
            "The max number of consecutive gaps at this level and this period is: "
            + str(consecutive_gaps.max())
            + " gaps.\n"
        )
        file.write(sample_hdr)
        file.write(str(consecutive_gaps[:25]))

        t3_msg = (
            f"TEST 3: {test3} - Are the resampled (at second level) and the original "
            "dataset of the same size? (so # rows is ok)"
        )
        logging.warning(t3_msg)
        gap_msg = (
            f"original_plus_gaps is:{original_plus_gaps} and resampled is: {resampled}. "
            "If resampled is greater, it means gaps at second level "
            "(that may not be material at minute level)."
        )
        logging.warning(gap_msg)
        file.write(t3_msg + "\n")
        file.write(gap_msg + "\n")

        logging.warning("TEST 4: " + str(test4) + " - Is the dataset free from any duplicates?")
        file.write("TEST 4: " + str(test4) + " - Is the dataset free from any duplicates?\n")

        t5_msg = (
            "TEST 5: Number of market days (it should be an average of 251 market days "
            f"a year +/-1 normally). # days is:{len(list_of_days)}"
        )
        logging.warning(t5_msg)
        file.write(t5_msg + "\n")

        logging.info("")
        logging.info("If any test fails, run quality checks.")
        file.write("If any test fails, run quality checks.\n")


def define_global_settings(output_path, quarter, selected, year, level, dev=False):
    # Split 1s and dev runs by month, 5s-30s by quarter, and minute frequencies by year.
    if dev or level == "1s":
        start_date, end_date = get_dates_month(year=year, month=quarter)
        year = str(year)
        quarter = str(quarter)
    elif "min" not in level:
        start_date, end_date = get_dates_quarter(year, quarter)
        year = str(year)
        quarter = str(quarter)
    else:
        year = str(year)
        quarter = str(quarter)
        start_date = year + "-01-01"
        end_date = year + "-12-31"

    indexes_and_symbols = {
        "S&P500": "SPY",
        "NASDAQ": "QQQ",
        "DOWJONES": "DIA",
        "IBEX": "EWP",
    }

    eft = list(indexes_and_symbols.keys())[selected]
    symbol = indexes_and_symbols[eft]
    run_id = "[" + "_".join([symbol, level, year, quarter]) + "]"

    result_path = (
        os.path.join(output_path, "analysis", "quantquote", f"{level}-level", eft) + os.sep
    )

    # Include one extra trailing day so t+1 targets on the period boundary remain populated.
    dates = pd.date_range(start_date, periods=(get_datediff(start_date, end_date) + 1), freq="D")
    result_filepath_preprocessed = (
        result_path
        + eft
        + "_["
        + str(dates[0])[:10]
        + "_to_"
        + str(dates[len(dates) - 1])[:10]
        + "].csv.gz"
    )
    result_filepath_processed = (
        result_path + eft + "_(" + start_date + "_to_" + end_date + ")_indicators.csv"
    )

    return (
        result_filepath_processed,
        result_filepath_preprocessed,
        result_path,
        symbol,
        year,
        quarter,
        dates,
        end_date,
        start_date,
        run_id,
    )


def read_and_merge_collection(config, dates, symbol):
    dataframes = []
    subdir = config["src_subdirectory"].strip("/\\")

    for date in dates:
        folder_aux = str(date)[:10].replace("-", "")
        csv_path = (
            Path(config["data_path"])
            / subdir
            / folder_aux
            / (symbol.lower() + config["input_file_extension"])
        )
        print(str(csv_path))
        if csv_path.exists():
            print(date)
            new_df = pd.read_csv(csv_path, sep=",", header=None)
            new_df.columns = [
                "milliseconds",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "suspicious",
            ]
            new_df = new_df.astype("double", copy=False)
            new_df["datetime"] = pd.Timestamp(date)
            dataframes.append(new_df)

    if not dataframes:
        raise FileNotFoundError(
            f"No raw CSV files found for symbol '{symbol}' under '{config['data_path']}'."
        )

    df = pd.concat(dataframes)
    df = df.drop_duplicates(
        ["milliseconds", "open", "high", "low", "close", "volume", "suspicious", "datetime"]
    )
    return df


def apply_corrections(df):
    # QuantQuote encodes intraday time as ms from midnight (09:30 = 34.2M ms, 16:00 = 57.6M ms).
    # Pre/post-market ticks are kept here for indicator warm-up; volume stays float for TA-Lib.
    midnight_sec = df["datetime"].astype("datetime64[ns]").astype(np.int64) // 10**9
    df["timestamp"] = (midnight_sec * 1000) + df["milliseconds"]
    df["timestamp_r"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.index = df["timestamp_r"]
    df = df.sort_index()

    # Raw second-level prices are stored as integers scaled by 1e4.
    for column in ["high", "low", "open", "close"]:
        df[column] = df[column] / 10000.0
    return df


def resampling_data(df, end_date, level, start_date, fill_missing_values=1):
    ohlc_dict = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    aux = df.resample(level).agg(ohlc_dict)
    aux = aux[(aux.index > start_date) & (aux.index <= end_date + " 23:59:59")].copy()
    list_of_days = df["datetime"].dt.date.unique()
    aux["datetime"] = aux.index.date

    # Keep pre-market buffer (20m at 1s, 60m at 5s-30s, full day for min) so 30-bar MAs warm up.
    if level == "1s":
        start_time, end_time = "09:10", "16:20"
    elif "min" not in level:
        start_time, end_time = "08:30", "16:20"
    else:
        start_time, end_time = "00:00", "23:59"
    df = aux[aux["datetime"].isin(list_of_days)].between_time(start_time, end_time).copy()

    # Mode 1 sets missing volume to 0 and propagates prior close to OHLC; Mode 2 ffills all five.
    if fill_missing_values == 1:
        df["gap"] = np.where(df["close"].isna(), 1.0, 0.0)
        df["volume"] = df["volume"].fillna(0)
        df["close"] = df["close"].ffill()
        df["open"] = df["open"].fillna(df["close"])
        df["low"] = df["low"].fillna(df["close"])
        df["high"] = df["high"].fillna(df["close"])
        df["datetime"] = df.index
        df["timestamp"] = df["datetime"].astype("datetime64[ns]").astype(np.int64) // 10**9
    elif fill_missing_values == 2:
        df["gap"] = np.where(df["close"].isna(), 1.0, 0.0)
        df["volume"] = df["volume"].ffill()
        df["close"] = df["close"].ffill()
        df["open"] = df["open"].ffill()
        df["low"] = df["low"].ffill()
        df["high"] = df["high"].ffill()
        df["datetime"] = df.index
        df["timestamp"] = df["datetime"].astype("datetime64[ns]").astype(np.int64) // 10**9
    return df


def create_feature_set(df):
    # Keep current bar t plus 4 lagged steps (t-1..t-4) for each OHLCV series.
    timeseries = ["low", "close", "open", "high", "volume"]
    ohlcv_timeseries_length = 5

    for column in timeseries:
        for i in range(1, ohlcv_timeseries_length):
            df[f"{column}_t-{i}"] = df[column].shift(i)

    # Default lookback is 10 bars, with multi-horizon moving averages at [5, 10, 20, 30] bars.
    default_timerange = 10
    extra_timeranges = [
        default_timerange // 2,
        default_timerange,
        default_timerange * 2,
        default_timerange * 3,
    ]

    # Single-output indicators bind one column; multi-output ones (BBANDS, MACD, STOCH) unpack all.
    indicator = define_indicators()
    for key, fn in indicator.items():
        if key in ["ema", "sma", "wma", "trima"]:
            for timerange in extra_timeranges:
                df[f"{key}_{timerange}"] = fn(df, timeperiod=timerange)
        elif key not in ["bbands", "aroon", "stoch", "macd", "macdfix", "stochf"]:
            df[f"{key}_{default_timerange}"] = fn(df, timeperiod=default_timerange)
        else:
            key_output = fn(df, timeperiod=default_timerange)
            for col_name in key_output.columns:
                df[f"{key}_{col_name}"] = key_output[col_name]
    return df


def label_dataset(df, end_date, start_date):
    # Compute one-step-ahead closing price direction (binary {0, 1} and ternary {-1, 0, 1}).
    df["close_t+1"] = df["close"].shift(-1)
    df["gap_t+1"] = df["gap"].shift(-1)

    df["binary_label"] = np.where(df["close_t+1"] > df["close"], 1, 0)
    df["label"] = np.select(
        [
            df["close_t+1"] > df["close"],
            df["close_t+1"] == df["close"],
            df["close_t+1"] < df["close"],
        ],
        [1.0, 0.0, -1.0],
        default=np.nan,
    )

    df = df[(df["datetime"] > start_date) & (df["datetime"] <= end_date + " 23:59:59")]
    print(len(df))
    df = df.between_time("09:30", "16:00", inclusive="both")
    print(len(df))
    return df


def save_result(result_filepath_processed, df):
    columns_selected = [
        "datetime",
        "rsi_10",
        "willr_10",
        "adosc_10",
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
        "obv_10",
        "roc_10",
        "rocr_10",
        "stochf_fastk",
        "stochf_fastd",
        "aroon_aroondown",
        "aroon_aroonup",
        "medprice_10",
        "typprice_10",
        "wclprice_10",
        "atr_10",
        "macdfix_macd",
        "mfi_10",
        "sar_10",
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
        "binary_label",
        "label",
        "gap_t+1",
        "close_t+1",
    ]
    os.makedirs(os.path.dirname(result_filepath_processed), exist_ok=True)
    output = pd.DataFrame(df, columns=columns_selected)
    output.to_csv(result_filepath_processed + ".gz", sep=";", index=False, compression="gzip")


def print_class_distribution(result_path, symbol, df, end_date, level, start_date):
    label_zero = len(df[df["binary_label"] == 0])
    label_one = len(df[df["binary_label"] == 1])

    label_z0 = len(df[(df["label"] == 0) & (df["gap_t+1"] == 0)])
    label_o0 = len(df[(df["label"] == 1) & (df["gap_t+1"] == 0)])
    label_t0 = len(df[(df["label"] == 2) & (df["gap_t+1"] == 0)])
    label_z1 = len(df[(df["label"] == 0) & (df["gap_t+1"] == 1)])
    label_o1 = len(df[(df["label"] == 1) & (df["gap_t+1"] == 1)])
    label_t1 = len(df[(df["label"] == 2) & (df["gap_t+1"] == 1)])

    total_binary = label_one + label_zero
    total_gap_split = label_o0 + label_z0 + label_t0 + label_o1 + label_z1 + label_t1

    os.makedirs(result_path, exist_ok=True)
    dist_path = os.path.join(
        result_path, f"Class_distribution_EFT{symbol}_{level}-level_[{start_date}-{end_date}].txt"
    )
    with open(dist_path, "w", encoding="utf-8") as file:
        file.write("Binary Label: 0=remains or decreases / 1=increases")
        file.write("0 in " + str(100 * float(label_zero) / total_binary) + "%")
        file.write("1 in " + str(100 * float(label_one) / total_binary) + "%")
        file.write("---")
        file.write(
            "NON-GAP in T+1: Percentage of records that don't occur before a gap splitted by label"
        )
        file.write("0 in " + str(100 * (float(label_z0) / total_gap_split)) + "%")
        file.write("1 in " + str(100 * (float(label_o0) / total_gap_split)) + "%")
        file.write("2 in " + str(100 * (float(label_t0) / total_gap_split)) + "%")
        file.write(" ")
        file.write("GAP in T+1: Percentage of records that occur before a gap splitted by label")
        file.write("0 in " + str(100 * (float(label_z1) / total_gap_split)) + "%")
        file.write("1 in " + str(100 * (float(label_o1) / total_gap_split)) + "%")
        file.write("2 in " + str(100 * (float(label_t1) / total_gap_split)) + "%")
        file.write("\n")


def plot_prices_and_volumes(quarter, result_path, symbol, year, df, level):
    os.makedirs(result_path, exist_ok=True)
    suffix = ("_" + str(quarter)) if "min" not in level else ""

    df.plot(x="datetime", y=["open", "close", "sma_10", "sma_30"])
    plt.savefig(
        os.path.join(result_path, f"prices_{symbol}_lvl{level}_{year}{suffix}.pdf"),
        bbox_inches="tight",
    )
    plt.close()

    df.plot(x="datetime", y=["volume"])
    plt.savefig(
        os.path.join(result_path, f"volume_{symbol}_lvl{level}_{year}{suffix}.pdf"),
        bbox_inches="tight",
    )
    plt.close()


def create_dataset(config, level, selected, year, quarter=None, dev=False):
    """Ingest raw daily CSVs for one period, compute indicators and labels, and export outputs."""
    (
        result_filepath_processed,
        result_filepath_preprocessed,
        result_path,
        symbol,
        year,
        quarter,
        dates,
        end_date,
        start_date,
        run_id,
    ) = define_global_settings(config["output_path"], quarter, selected, year, level, dev)
    os.makedirs(result_path, exist_ok=True)

    # Concatenate daily files first; day-start indicator warm-up rows are trimmed during merge.
    logging.info(run_id + "  1/8 - Putting together and cleaning dataset")
    df = read_and_merge_collection(config, dates, symbol)
    df = apply_corrections(df)

    logging.info(run_id + "  2/8 - Running tests")
    if "min" in level:
        run_tests_minutes(df, result_path, level, start_date, end_date)
    else:
        run_tests_seconds(df, result_path, level, start_date, end_date)

    logging.info(
        run_id + "  3/8 - Sampling data at the required level and saving intermediate results"
    )
    df = resampling_data(df, end_date, level, start_date)
    df.to_csv(result_filepath_preprocessed, sep=";", index=False, compression="gzip")

    logging.info(
        run_id + "  4/8 Creating feature set: computing technical indicators and time series"
    )
    create_feature_set(df)

    logging.info(run_id + "  5/8 Labeling dataset")
    df = label_dataset(df, end_date, start_date)

    logging.info(run_id + "  6/8 - Saving result in CSV format")
    save_result(result_filepath_processed, df)

    logging.info(run_id + "  7/8 - Printing class distribution")
    print_class_distribution(result_path, symbol, df, end_date, level, start_date)

    logging.info(run_id + "  8/8 - Plotting prices and volumes")
    plot_prices_and_volumes(quarter, result_path, symbol, year, df, level)


def iterate_through_periods(eft, lvl, years, n_periods, config):
    """Iterate across years and sub-periods (12 months for 1s, 4 quarters for 5s-30s, 1 yearly)."""
    for yr in years:
        logging.info(f"Year: {yr}")
        period_label = "month" if lvl == "1s" else "quarter" if "min" not in lvl else "iteration"
        for p in range(n_periods):
            logging.info(f"Starting {period_label}:{p + 1}")
            create_dataset(
                config=config,
                level=lvl,
                selected=eft,
                year=yr,
                quarter=None if "min" in lvl else p + 1,
            )


def compute(config_path="./config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f.read())

    define_indicators()
    order = config.get("src_subdirectory", "").strip("/\\")
    levels = config["levels"][order] if isinstance(config["levels"], dict) else config["levels"]
    years = config["years"][order] if isinstance(config["years"], dict) else config["years"]

    if config["uncompress"]:
        print(uncompress_src(config["zipfile_path"]))

    for eft in config["efts"]:
        logging.info(f"Processing ETF index: {eft}")
        for lvl in levels:
            logging.info(f"Level: {lvl}")
            if config["dev_period"]:
                logging.info("Processing devset:")
                create_dataset(
                    config=config, level=lvl, selected=eft, year=2014, quarter=12, dev=True
                )
            else:
                n_periods = 12 if lvl == "1s" else 4 if "min" not in lvl else 1
                iterate_through_periods(eft, lvl, years, n_periods, config)


if __name__ == "__main__":
    compute()
