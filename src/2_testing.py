# Cross-ETF and cross-frequency consistency checks for processed indicator datasets.
# Author: Andres L. Suarez-Cetrulo

import datetime
import glob
import logging
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import yaml

SLASH = os.path.sep
EQUIVALENCE = {
    "s": 1,
    "min": 60,
    "h": 3600,
    "d": 86400,
}
LOGLEVEL = logging.DEBUG


def get_datetime_format(date):
    return time.strptime(date, "%Y-%m-%d")


def show_missing_values(dates, df_name, df):
    logging.debug(
        f"Printing list of dates with missing values in {df_name} level (e.g. NA and nulls)."
    )
    logging.debug(str(np.unique(dates.index.time)))
    logging.debug(f"Showing full DF for only rows with missing values in {df_name} level")
    logging.debug(df[df.isna().any(axis=1)].to_string())

    logging.debug(f"Returning the list of columns which have missing values in {df_name} level")
    nulls = [col for col, has_na in df.isna().any().items() if has_na]
    logging.debug(nulls)


def set_logging(config):
    os.makedirs(config["path"], exist_ok=True)
    eft_label = str(config["efts"]).replace("'", "")
    logname = (
        f"{eft_label} Tests across files starting with {config['levels'][0]} "
        f"level and period ({config['start']}-{config['end']}).log"
    )
    logging.basicConfig(filename=os.path.join(config["path"], logname))
    logger = logging.getLogger()
    logger.setLevel(LOGLEVEL)
    logging.info("")


def log_new_execution(config):
    now_str = datetime.datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d %H:%M:%S")
    logging.info(f"New execution at: {now_str}")
    logging.info("Logging config settings:")
    logging.info(config)


def log_iteration(config):
    eft_clean = str(config["eft"]).replace("'", "")
    logging.info(
        f"Start of test for {eft_clean} {config['level']} level on period: "
        f"{config['start']} to {config['end']}"
    )


def _select_featureset(conf):
    # 15min and 30min drop MACD/PPO and 20-30 bar MAs so windows do not span across trading days.
    key = "columns" + conf["level"]
    base = conf[key] if conf["level"] in ["15min", "30min"] else conf["columns"]
    return list(base)


def load_config(config_path="./config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f.read())["merging"]

    config["path"] = config["src_path"]
    config["filename_pattern"] = config["eft"] + "_*_indicators.csv.gz"
    config["start_date"] = get_datetime_format(config["start"])
    config["end_date"] = get_datetime_format(config["end"])
    config["name"] = "_".join([config["eft"], config["output_subname"], config["level"]]) + "-level"
    config["output"] = os.path.join(config["path"], config["name"])
    config["featureset"] = _select_featureset(config)
    return config


def new_config(nconf):
    """Build per-level/per-ETF test config including gap_t+1 in the inspected feature set."""
    nconf = nconf.copy()
    nconf["path"] = os.path.join(nconf["src_path"], f"{nconf['level']}-level", nconf["eft"]) + SLASH
    nconf["filename_pattern"] = nconf["eft"] + "_*_indicators.csv.gz"
    nconf["start_date"] = get_datetime_format(nconf["start"])
    nconf["end_date"] = get_datetime_format(nconf["end"])
    nconf["name"] = "_".join([nconf["eft"], nconf["output_subname"], nconf["level"]]) + "-level"
    nconf["output"] = os.path.join(nconf["path"], nconf["name"])
    nconf["featureset"] = _select_featureset(nconf)

    # Append gap_t+1 only for cross-level gap auditing; ARFF export excludes this diagnostic column.
    if "gap_t+1" not in nconf["featureset"]:
        nconf["featureset"].append("gap_t+1")
    return nconf


def load_data(conf, min_time=""):
    frames = []
    pattern = os.path.join(conf["path"], conf["filename_pattern"])

    for filename in sorted(glob.glob(pattern)):
        base = os.path.basename(filename)
        aux_dates = base.removeprefix(f"{conf['eft']}_(").removesuffix(")_indicators.csv.gz")
        dates = aux_dates.split("_to_")

        if (
            get_datetime_format(dates[0]) >= conf["start_date"]
            and get_datetime_format(dates[1]) <= conf["end_date"]
        ):
            logging.info(f"Importing data period {dates[0]} to {dates[1]}.")
            new_df = pd.read_csv(filename, encoding="utf-8", index_col=0, sep=";")
            new_df["datetime"] = new_df.index
            new_df.index = pd.to_datetime(new_df.index)

            if min_time == "":
                rows_to_remove = int(conf["rows_per_day_to_remove"][str(conf["level"])])
                min_time = "09:30" if rows_to_remove == 0 else get_min_time(conf, new_df)
            new_df = new_df.between_time(min_time, "16:00")
            frames.append(new_df)

    if not frames:
        return pd.DataFrame(columns=conf["featureset"]), min_time

    df_full = pd.concat(frames)
    logging.info("Data read.")
    logging.warning(
        df_full.groupby([df_full.index.year, df_full.index.month, df_full.index.day])
        .agg({"count"})
        .to_string()
    )
    return df_full[conf["featureset"]], min_time


def get_min_time(conf, df):
    rows_to_remove = int(conf["rows_per_day_to_remove"][str(conf["level"])])
    return min(df[rows_to_remove:].index.tolist()).time()


def split_level(txt, seps):
    for sep in sorted(seps, key=len, reverse=True):
        if txt.endswith(sep):
            return [txt[: -len(sep)].strip(), sep]
    raise ValueError(f"Unrecognized frequency level '{txt}' for units {seps}")


def plot_stats(cl_df, ol_df, scl, sol):
    ratio = float(scl) / float(sol)
    logging.info(
        f"Iterated level DF has a length of: {len(ol_df)} versus a length of: {len(cl_df)}. "
        f"The equivalence should be of: cdf = {ratio}*odf"
    )
    logging.info("Current DF cdf stats: " + cl_df.describe().to_string())
    logging.info("Compared DF odf stats: " + ol_df.describe().to_string())


def test_subsets(df1, df2):
    # Verify that every timestamp in the coarser level exists in the finer level.
    key_diff = set(df1.index).difference(df2.index)
    where_diff = df1.index.isin(key_diff)
    logging.info("Logging difference:")
    logging.info(df1[where_diff])

    assert len(df1[where_diff]) == 0
    logging.debug("Test 2 PASSED: No missing subsets (rows based on datetime) at lower levels.")


def test_number_of_rows(cl_df, ol_df, comparison_type, scl, sol):
    len_cdf = len(cl_df)
    len_odf = len(ol_df)

    if comparison_type == "eft":
        cl_df = cl_df.copy()
        cl_df.index = pd.to_datetime(cl_df.index)
        logging.debug(len(np.unique(cl_df.index.date)))
        logging.debug(f"Size of c_eft: {len_cdf}")
        logging.debug(f"Size of o_eft: {len_odf}")

        test = len_cdf == len_odf
        status = " PASSED" if test else " NOT PASSED"
        logging.info(
            "Test 0: Length of both EFTs have the same length for the same periods "
            f"and level:{status}"
        )
        test_subsets(ol_df, cl_df)
        assert test
    else:
        cl_copy = cl_df.copy()
        ol_copy = ol_df.copy()
        cl_copy["stridx"] = cl_copy.index.astype(str)
        ol_copy["stridx"] = ol_copy.index.astype(str)

        logging.info(pd.Series(cl_copy["stridx"].str.split(" ").iloc[0]).map(Counter).sum())
        logging.info(len(cl_copy[cl_copy["stridx"].str.contains("2015-01-02")]))
        logging.info(len(ol_copy[ol_copy["stridx"].str.contains("2015-01-02")]))

        ratio = float(scl) / float(sol)
        n_days = len(np.unique(pd.to_datetime(cl_copy.index).date))
        logging.info(len_cdf * ratio * n_days - (ratio * n_days) + n_days)
        logging.info(len_cdf * ratio - ratio + 1)
        logging.info(len_odf * sol)


def max_and_min_dates(cl_df, ol_df):
    cl_dates = pd.to_datetime(cl_df.index)
    ol_dates = pd.to_datetime(ol_df.index)
    logging.info(f"Max and min dates in current DF are: {cl_dates.min()} - {cl_dates.max()}")
    logging.info(f"Max and min dates in compared DF are: {ol_dates.min()} - {ol_dates.max()}")


def any_nulls(cl_df, ol_df):
    # Exclude the final row because t+1 lookahead may be empty at the 16:00 close boundary.
    cl_trimmed = cl_df.iloc[:-1]
    ol_trimmed = ol_df.iloc[:-1]

    logging.info("Confirming that both current and compared datasets have no missing values:")
    passed = (
        len(cl_trimmed[cl_trimmed.isna().any(axis=1)]) == 0
        and len(ol_trimmed[ol_trimmed.isna().any(axis=1)]) == 0
    )
    logging.info("PASSED" if passed else "NOT PASSED")

    if not passed:
        aux_cl = cl_trimmed[cl_trimmed.isna().any(axis=1)].copy()
        aux_cl.index = pd.to_datetime(aux_cl.index)
        show_missing_values(dates=aux_cl, df_name="current", df=cl_trimmed)

        aux_ol = ol_trimmed[ol_trimmed.isna().any(axis=1)].copy()
        aux_ol.index = pd.to_datetime(aux_ol.index)
        show_missing_values(dates=aux_ol, df_name="compared", df=ol_trimmed)

    assert passed


def get_percentage_of_gaps(cl_df, ol_df):
    logging.debug("Printing percentage of gaps in current and compared levels")
    logging.info(len(cl_df[cl_df["gap_t+1"] == 1]) / len(cl_df))
    logging.info(len(ol_df[ol_df["gap_t+1"] == 1]) / len(ol_df))


def compare_levels(cl_df, ol_df, c_level, o_level, featureset):
    logging.info(f"Comparing o_level={o_level} against c_level={c_level}")

    # Convert both frequency labels to seconds (e.g. 30min -> 1800s) to check expected row ratios.
    scl = int(c_level[0]) * EQUIVALENCE[c_level[1]]
    sol = int(o_level[0]) * EQUIVALENCE[o_level[1]]

    plot_stats(cl_df, ol_df, scl, sol)

    if sol < scl and int(c_level[0]) % int(o_level[0]) == 0 and c_level[1] == o_level[1]:
        logging.info("Test 2: Check if lower levels miss any expected timestamp")
        test_subsets(cl_df, ol_df)

    logging.info("Test 3: Max and Min dates:")
    max_and_min_dates(cl_df, ol_df)

    common_features = [col for col in featureset if col in cl_df.columns and col in ol_df.columns]
    logging.info("Test 4: Any null values?")
    any_nulls(cl_df[common_features], ol_df[common_features])

    logging.info("Test 5: Percentage of gaps.")
    get_percentage_of_gaps(cl_df, ol_df)


def compare_efts(ce_df, oe_df, c_eft, o_eft):
    # Non-US ETFs such as IBEX (EWP) may diverge in row counts due to distinct holiday calendars.
    logging.info(f"Comparing o_eft={o_eft} against c_eft={c_eft}")
    test_number_of_rows(ce_df, oe_df, "eft", 1, 1)


def run_tests_for_config(config):
    cl_df, min_time = load_data(config)

    logging.info("Comparing ETFs at the same frequency level:")
    for other_eft in config["compare_efts"]:
        oe_config = config.copy()
        oe_config["eft"] = other_eft
        oe_df, _ = load_data(new_config(oe_config))
        compare_efts(cl_df, oe_df, config["eft"], oe_config["eft"])

    logging.info("Comparing different frequency levels for the same ETF and period:")
    c_level = split_level(config["level"], list(EQUIVALENCE.keys()))
    for other_level in config["compare_against"]:
        ol_config = config.copy()
        ol_config["level"] = other_level
        ol_df, _ = load_data(new_config(ol_config), min_time)
        o_level = split_level(other_level, list(EQUIVALENCE.keys()))
        compare_levels(cl_df, ol_df, c_level, o_level, config["featureset"])


def run_tests(config_path="./config.yaml"):
    config = load_config(config_path)
    if "gap_t+1" not in config["featureset"]:
        config["featureset"].append("gap_t+1")
    set_logging(config)
    log_new_execution(config)

    for eft in config["efts"]:
        for period in config["periods"].values():
            for level in config["levels"]:
                config["eft"] = eft
                config["start"] = period[0]
                config["end"] = period[1]
                config["level"] = level
                log_iteration(config)
                run_tests_for_config(new_config(config))


if __name__ == "__main__":
    run_tests()
