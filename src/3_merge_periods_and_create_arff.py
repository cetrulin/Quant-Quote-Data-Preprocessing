# Period concatenation, overnight warm-up row trimming, and Weka/MOA ARFF export.
# Author: Andres L. Suarez-Cetrulo

import glob
import logging
import os
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml

SLASH = os.path.sep


def get_datetime_format(date):
    return time.strptime(date, "%Y-%m-%d")


def load_config(config_path="./config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f.read())["merging"]

    config["path"] = (
        os.path.join(config["src_path"], f"{config['level']}-level", config["eft"]) + SLASH
    )
    config["filename_pattern"] = config["eft"] + "_*_indicators.csv.gz"
    config["start_date"] = get_datetime_format(config["start"])
    config["end_date"] = get_datetime_format(config["end"])
    config["name"] = "_".join([config["eft"], config["output_subname"], config["level"]]) + "-level"
    config["output"] = os.path.join(config["path"], config["name"])

    # Coarser 15min and 30min streams drop long-window indicators to prevent cross-day dependencies.
    config["featureset"] = (
        config["columns" + config["level"]]
        if config["level"] in ["15min", "30min"]
        else config["columns"]
    )
    return config


def save_dataset(config, df):
    os.makedirs(config["path"], exist_ok=True)
    logging.info("Saving csv file...")
    if config["export_csv"]:
        df.to_csv(
            os.path.join(config["path"], config["name"] + ".csv.gz"),
            sep=",",
            index=False,
            compression="gzip",
        )

    if config["export_arff"]:
        # Exclude datetime index so Weka CSVLoader emits numeric attributes plus the target label.
        df.to_csv(os.path.join(config["path"], config["name"] + ".csv"), sep=",", index=False)
        logging.info("Creating arff file...")
        create_arff_file(config)
        delete_csv(config)


def create_arff_file(config):
    csv_file = config["output"] + ".csv"
    arff_file = config["output"] + ".arff"
    command = [
        "java",
        config["java_mem"],
        "-classpath",
        config["wekadev_libpath"],
        "weka.core.converters.CSVLoader",
        csv_file,
    ]
    log_and_print(f"Running Weka CSVLoader: {' '.join(command)} > {arff_file}")
    with open(arff_file, "w", encoding="utf-8") as f:
        subprocess.run(command, stdout=f, check=True)


def log_and_print(string):
    print(string)
    logging.info(string)


def delete_csv(config):
    Path(config["output"] + ".csv").unlink(missing_ok=True)


def run_bash(command):
    try:
        byteoutput = subprocess.check_output(command)
        return byteoutput.decode("UTF-8").rstrip()
    except subprocess.CalledProcessError as e:
        print("Error running command.", e.output)
        return None


def get_min_time(conf, df):
    rows_to_remove = int(conf["rows_per_day_to_remove"][str(conf["level"])])
    return min(df[rows_to_remove:].index.tolist()).time()


def merge(config_path="./config.yaml"):
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    config = load_config(config_path)
    frames = []
    pattern = os.path.join(config["path"], config["filename_pattern"])

    for filename in sorted(glob.glob(pattern)):
        base = os.path.basename(filename)
        aux_dates = base.removeprefix(f"{config['eft']}_(").removesuffix(")_indicators.csv.gz")
        dates = aux_dates.split("_to_")

        if (
            get_datetime_format(dates[0]) >= config["start_date"]
            and get_datetime_format(dates[1]) <= config["end_date"]
        ):
            logging.info(f"Importing data period {dates[0]} to {dates[1]}.")
            new_df = pd.read_csv(filename, encoding="utf-8", index_col=0, sep=";")
            new_df["datetime"] = new_df.index
            new_df.index = pd.to_datetime(new_df.index)

            # Trim morning warm-up rows whose rolling windows depend on the prior trading session.
            rows_to_remove = int(config["rows_per_day_to_remove"][str(config["level"])])
            min_time = "09:30" if rows_to_remove == 0 else get_min_time(config, new_df)
            frames.append(new_df.between_time(min_time, "16:00")[config["featureset"]])

    df = pd.concat(frames) if frames else pd.DataFrame(columns=config["featureset"])
    save_dataset(config, df)
    logging.info("Done!")
    return df


if __name__ == "__main__":
    merge()
