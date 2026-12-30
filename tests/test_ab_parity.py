"""Bit-exact A/B output parity tests comparing modernized src/ against v0.1.0-proteus (3503f05)."""

from __future__ import annotations

import shutil
import subprocess
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tests.test_preprocessing import (
    REPO_ROOT,
    TRADING_DATES_CSV,
    WEKA_JAR,
    _has_java,
    _load_src_module,
    _write_synthetic_minute_order,
    _write_synthetic_second_order,
)

BASELINE_COMMIT = "3503f05cece38628bf89215a461c4bb2198b357a"


def _git_has_baseline() -> bool:
    if shutil.which("git") is None:
        return False
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{BASELINE_COMMIT}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _git_show(rel_path: str) -> str:
    proc = subprocess.run(
        ["git", "show", f"{BASELINE_COMMIT}:{rel_path}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _load_legacy_module(rel_path: str, alias: str, transform_fn=None) -> types.ModuleType:
    """Load baseline 3503f05 script with minimal Python 3.10+/Pandas 2.x API shims ONLY."""
    src = _git_show(rel_path)
    if transform_fn is not None:
        src = transform_fn(src)
    mod = types.ModuleType(alias)
    mod.__file__ = str(REPO_ROOT / rel_path)
    exec(compile(src, f"baseline_3503f05:{rel_path}", "exec"), mod.__dict__)
    return mod


def _shim_rawdata_1(src: str) -> str:
    old_gap_block = (
        "df['gap'] = df.close\n"
        "        df.gap.where(df.gap.isnull(), 0, inplace=True)\n"
        "        df['gap'] = df['gap'].fillna(1)"
    )
    return (
        src.replace("import datetime, timedelta", "import datetime")
        .replace(", infer_datetime_format=True", "")
        .replace(
            "return round((d2 - d1).total_seconds() / 3600 / 24, 0)",
            "return int(round((d2 - d1).total_seconds() / 3600 / 24, 0))",
        )
        .replace("default_timerange / 2", "default_timerange // 2")
        .replace("include_end=True", "inclusive='both'")
        .replace(old_gap_block, "df['gap'] = np.where(df['close'].isnull(), 1.0, 0.0)")
    )


def _shim_rawdata_new(src: str) -> str:
    old_mode1 = (
        "df['gap'] = df.close\n\n"
        "    if options['fill_missing_values_mode'] == 1:\n"
        "        # 1 if the record was a gap\n"
        "        df.gap.where(df.gap.isnull(), 0, inplace=True)\n"
        "        df['gap'] = df['gap'].fillna(1)"
    )
    new_mode1 = (
        "if options['fill_missing_values_mode'] == 1:\n"
        "        df['gap'] = np.where(df['close'].isnull(), 1.0, 0.0)"
    )
    old_mode2 = (
        "elif options['fill_missing_values_mode'] == 2:\n"
        "        # 1 if the record was a gap\n"
        "        df.gap.where(df.gap.isnull(), 0, inplace=True)\n"
        "        df['gap'] = df['gap'].fillna(1)"
    )
    new_mode2 = (
        "elif options['fill_missing_values_mode'] == 2:\n"
        "        df['gap'] = np.where(df['close'].isnull(), 1.0, 0.0)"
    )
    old_mode0 = "elif options['fill_missing_values_mode'] == 0:\n        df.dropna(inplace=True)"
    new_mode0 = (
        "elif options['fill_missing_values_mode'] == 0:\n"
        "        df['gap'] = df.close\n"
        "        df.dropna(inplace=True)"
    )
    old_resample = (
        "aux = df.resample(level, {'close': 'ohlc', 'volume': 'sum'})\n"
        "        aux.columns = [col[1] for col in aux.columns]"
    )
    new_resample = (
        "aux = pd.concat(\n"
        "            [df['close'].resample(level).ohlc(), df[['volume']].resample(level).sum()],\n"
        "            axis=1,\n"
        "        )"
    )
    return (
        _shim_rawdata_1(src)
        .replace(old_mode1, new_mode1)
        .replace(old_mode2, new_mode2)
        .replace(old_mode0, new_mode0)
        .replace(old_resample, new_resample)
        .replace("selected=eft, year=2014", "eft_symbol=eft, year=2014")
    )


def _shim_merge_3(src: str) -> str:
    return src.replace(
        "df = df.append(new_df.between_time(min_time, '16:00')[config['featureset']])",
        "df = pd.concat([df, new_df.between_time(min_time, '16:00')[config['featureset']]])",
    ).replace(
        " '>', config['output'] + '.arff']",
        "]",
    )


def _shim_mahab(src: str) -> str:
    old_sort = (
        "states_dict[i] = mah_state\n"
        "                states_dict[i].sort_index(ascending=True, inplace=True)"
    )
    return (
        src.replace("config: dict()", "config: dict")
        .replace("all_files: list()) -> list():", "all_files: list) -> list:")
        .replace("periods: ()", "periods: tuple")
        .replace(
            "pd.read_csv('trading_dates_Q11998_to_Q32021.csv')",
            f"pd.read_csv({str(TRADING_DATES_CSV)!r})",
        )
        .replace(old_sort, "states_dict[i] = mah_state.sort_index(ascending=True)")
    )


@pytest.mark.skipif(not _git_has_baseline(), reason="Baseline commit 3503f05 not in git history")
def test_ab_parity_1_rawdata_and_3_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    legacy_1 = _load_legacy_module("src/1_rawdata_processing.py", "legacy_raw1", _shim_rawdata_1)
    legacy_3 = _load_legacy_module(
        "src/3_merge_periods_and_create_arff.py", "legacy_merge3", _shim_merge_3
    )
    modern_1 = _load_src_module("1_rawdata_processing.py", "modern_raw1")
    modern_3 = _load_src_module("3_merge_periods_and_create_arff.py", "modern_merge3")

    data_dir = tmp_path / "raw_data"
    days = ["2014-12-01", "2014-12-02", "2014-12-03", "2015-01-02"]
    _write_synthetic_second_order(data_dir, days, symbol="spy")

    with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f.read())

    out_legacy = tmp_path / "legacy_out"
    out_modern = tmp_path / "modern_out"

    for label, out_root, run_1, run_3 in [
        ("legacy", out_legacy, legacy_1, legacy_3),
        ("modern", out_modern, modern_1, modern_3),
    ]:
        work_dir = tmp_path / f"work_{label}"
        work_dir.mkdir(parents=True, exist_ok=True)
        (out_root / "analysis" / "quantquote" / "1min-level" / "S&P500").mkdir(
            parents=True, exist_ok=True
        )
        (out_root / "analysis" / "quantquote" / "30s-level" / "S&P500").mkdir(
            parents=True, exist_ok=True
        )

        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg["data_path"] = str(data_dir) + "/"
        cfg["output_path"] = str(out_root) + "/"
        cfg["src_subdirectory"] = "242321_csv/"
        cfg["input_file_extension"] = ".csv"
        cfg["uncompress"] = False
        cfg["dev_period"] = True
        cfg["efts"] = [0]
        cfg["levels"] = ["1min", "30s"]
        cfg["years"] = [2014]

        cfg["merging"]["eft"] = "S&P500"
        cfg["merging"]["level"] = "1min"
        cfg["merging"]["start"] = "2014-12-01"
        cfg["merging"]["end"] = "2014-12-31"
        cfg["merging"]["output_subname"] = "devset"
        cfg["merging"]["src_path"] = str(out_root / "analysis" / "quantquote") + "/"
        cfg["merging"]["export_csv"] = True
        cfg["merging"]["export_arff"] = _has_java()
        cfg["merging"]["wekadev_libpath"] = str(WEKA_JAR)

        with open(work_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        monkeypatch.chdir(work_dir)
        run_1.compute()
        run_3.merge()

    for lvl in ("1min", "30s"):
        leg_dir = out_legacy / "analysis" / "quantquote" / f"{lvl}-level" / "S&P500"
        mod_dir = out_modern / "analysis" / "quantquote" / f"{lvl}-level" / "S&P500"

        for csv_name, sep in [
            ("S&P500_[2014-12-01_to_2015-01-01].csv.gz", ";"),
            ("S&P500_(2014-12-01_to_2014-12-31)_indicators.csv.gz", ";"),
        ]:
            df_leg = pd.read_csv(leg_dir / csv_name, sep=sep)
            df_mod = pd.read_csv(mod_dir / csv_name, sep=sep)
            pd.testing.assert_frame_equal(df_leg, df_mod, check_exact=True)

        for txt_name in [
            f"Tests_EFT{lvl}-level_[2014-12-01-2014-12-31].txt",
            f"Class_distribution_EFTSPY_{lvl}-level_[2014-12-01-2014-12-31].txt",
        ]:
            assert (leg_dir / txt_name).read_text(encoding="utf-8") == (
                mod_dir / txt_name
            ).read_text(encoding="utf-8")

    # Compare merged CSV.GZ and Weka ARFF bit-for-bit.
    leg_1m = out_legacy / "analysis" / "quantquote" / "1min-level" / "S&P500"
    mod_1m = out_modern / "analysis" / "quantquote" / "1min-level" / "S&P500"
    pd.testing.assert_frame_equal(
        pd.read_csv(leg_1m / "S&P500_devset_1min-level.csv.gz"),
        pd.read_csv(mod_1m / "S&P500_devset_1min-level.csv.gz"),
        check_exact=True,
    )
    if _has_java():
        assert (leg_1m / "S&P500_devset_1min-level.arff").read_text(encoding="utf-8") == (
            mod_1m / "S&P500_devset_1min-level.arff"
        ).read_text(encoding="utf-8")


@pytest.mark.skipif(not _git_has_baseline(), reason="Baseline commit 3503f05 not in git history")
@pytest.mark.parametrize(
    ("resample_from_close", "fill_mode"),
    [(False, 1), (True, 1), (False, 2), (False, 0)],
)
def test_ab_parity_1_rawdata_new_orders_and_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resample_from_close: bool,
    fill_mode: int,
):
    legacy_new = _load_legacy_module(
        "src/1_rawdata_processing_new.py", "legacy_raw_new", _shim_rawdata_new
    )
    modern_new = _load_src_module("1_rawdata_processing_new.py", "modern_raw_new")

    data_dir = tmp_path / "raw_data"
    _write_synthetic_minute_order(data_dir, ["2014-12-01", "2014-12-02"], symbol="spy")

    with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f.read())

    out_legacy = tmp_path / "legacy_out"
    out_modern = tmp_path / "modern_out"

    for label, out_root, mod in [
        ("legacy", out_legacy, legacy_new),
        ("modern", out_modern, modern_new),
    ]:
        work_dir = tmp_path / f"work_{label}"
        work_dir.mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg["data_path"] = str(data_dir) + "/"
        cfg["output_path"] = str(out_root) + "/"
        # Legacy script derived config['order'] = src_subdirectory.replace('\\', '').
        cfg["src_subdirectory"] = "order_530886"
        cfg["file_prefix"]["order_530886"] = "table_"
        cfg["uncompress"] = False
        cfg["dev_period"] = False
        cfg["efts"] = [0]
        cfg["years"] = {"order_530886": [2014]}
        cfg["levels"] = {"order_530886": ["1h", "5min", "1min"]}
        cfg["options"] = {
            "resample_from_close": resample_from_close,
            "fill_missing_values_mode": fill_mode,
        }
        # Legacy concatenated data_path + src_subdirectory + folder_aux without os.sep.
        legacy_concat_target = Path(str(data_dir) + "/" + "order_530886")
        assert legacy_concat_target.is_dir()
        for d_sub in legacy_concat_target.iterdir():
            flat_alias = data_dir / f"order_530886{d_sub.name}"
            if not flat_alias.exists():
                flat_alias.symlink_to(d_sub)

        with open(work_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
        monkeypatch.chdir(work_dir)
        mod.compute()

    suffix = "no" if fill_mode > 0 else "with"
    for lvl in ("1h", "5min", "1min"):
        fname = f"S&P500_[2014-01-01_to_2015-01-01]_{suffix}_missing_data.csv.gz"
        df_leg = pd.read_csv(
            out_legacy / "analysis" / "quantquote" / f"{lvl}-level" / "S&P500" / fname, sep=";"
        )
        df_mod = pd.read_csv(
            out_modern / "analysis" / "quantquote" / f"{lvl}-level" / "S&P500" / fname, sep=";"
        )
        pd.testing.assert_frame_equal(df_leg, df_mod, check_exact=True)


@pytest.mark.skipif(not _git_has_baseline(), reason="Baseline commit 3503f05 not in git history")
def test_ab_parity_mahalanobis_and_create_ti(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    legacy_mahab = _load_legacy_module("src/select_mahab_series.py", "legacy_mahab", _shim_mahab)
    modern_mahab = _load_src_module("select_mahab_series.py", "modern_mahab")
    modern_ti = _load_src_module("create_ti.py", "modern_ti")

    quant_dir = tmp_path / "quantquote" / "5min-level" / "S&P500"
    quant_dir.mkdir(parents=True, exist_ok=True)
    trading_dates = pd.read_csv(TRADING_DATES_CSV)["trading_dates"].astype(str)
    iso_dates = trading_dates.apply(lambda x: f"{x[6:10]}-{x[3:5]}-{x[:2]}")

    for year, pattern_mode in [("2018", "mixed"), ("2019", "up"), ("2020", "down")]:
        yr_days = list(iso_dates[iso_dates.str.startswith(year)][:10])
        rows = []
        price = 240.0
        for d_idx, day in enumerate(yr_days):
            times = pd.date_range(f"{day} 09:30:00", f"{day} 16:00:00", freq="5min")
            for t_idx, ts in enumerate(times):
                if pattern_mode == "mixed":
                    delta = (
                        (0.7 if t_idx % 2 == 0 else -0.7)
                        if d_idx < 2
                        else (-0.25 if d_idx < 4 else 0.30)
                    )
                elif pattern_mode == "up":
                    delta = 0.14 if t_idx % 3 != 0 else -0.07
                else:
                    delta = -0.11 if t_idx % 3 != 0 else 0.08
                close_p = max(40.0, round(price + delta, 4))
                open_p = price
                rows.append(
                    {
                        "open": open_p,
                        "high": round(max(open_p, close_p) + 0.05, 4),
                        "low": round(min(open_p, close_p) - 0.05, 4),
                        "close": close_p,
                        "volume": float(900 + t_idx * 5),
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

    leg_seeds = tmp_path / "leg_seeds"
    mod_seeds = tmp_path / "mod_seeds"

    shared_overrides = {
        "years_to_explore": ["2020"],
        "desired_length": 45,
        "desired_abs_mean_tresh": 0.05,
        "path": str(tmp_path / "quantquote") + "/",
        "lvl_str": "m",
        "resample": True,
    }
    legacy_mahab.config.update({**shared_overrides, "output_path": str(leg_seeds)})
    _, leg_files = legacy_mahab.compute_minutes()

    _, mod_files = modern_mahab.compute_minutes(
        {
            **modern_mahab.config,
            **shared_overrides,
            "output_path": str(mod_seeds),
            "trading_dates_path": str(TRADING_DATES_CSV),
        }
    )
    assert len(leg_files) == len(mod_files) == 5

    for fname in (
        "spy_devset.csv",
        "spy_train.csv",
        "spy_mahalanobis_state_1.csv",
        "spy_mahalanobis_state_2.csv",
        "spy_mahalanobis_state_3.csv",
    ):
        pd.testing.assert_frame_equal(
            pd.read_csv(leg_seeds / "5min-level" / "1" / fname, sep=";"),
            pd.read_csv(mod_seeds / "5min-level" / "1" / fname, sep=";"),
            check_exact=True,
        )

    # Compare baseline 3503f05 create_ti.py directly against modernized create_ti.py.
    # Place input under '5m-level/20' so both scripts also execute the 10:05-15:58 trim branch.
    leg_p20 = tmp_path / "leg_ti_in" / "5m-level" / "20"
    leg_p20.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(leg_seeds / "5min-level" / "1" / "spy_train.csv", leg_p20 / "spy_train.csv")

    leg_work = tmp_path / "leg_ti_work"
    (leg_work / "tmp").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"files": [str(leg_p20 / "spy_train.csv")]}).to_csv(
        leg_work / "tmp" / "files_for_indicators_lvl-m.csv"
    )
    pd.DataFrame({"files": pd.Series([], dtype="str")}).to_csv(
        leg_work / "tmp" / "files_for_indicators_lvl-h.csv"
    )
    leg_ti_out = tmp_path / "leg_ti_out"
    leg_arff_out = tmp_path / "leg_arff_out"
    (leg_arff_out / "5m-level" / "20").mkdir(parents=True, exist_ok=True)

    raw_ti_src = _git_show("src/create_ti.py")
    old_weka_assign = (
        "wekadev_libpath = 'C:\\\\Users\\\\suare\\\\Workspace\\\\phd_cetrulin\\\\"
        "moa-2017.06-sources\\\\lib\\\\weka-dev-3.7.12.jar'"
    )
    old_res_assign = (
        "RESULT_PATH = os.sep.join(['C:', 'Users', 'suare', 'PycharmProjects', "
        "'QuantQuoteDataPreprocessing', 'out'])"
    )
    shimmed_ti_src = (
        raw_ti_src.replace(old_weka_assign, f"wekadev_libpath = {str(WEKA_JAR)!r}")
        .replace(" '>', output.replace('_ind', '') + '.arff']", "]")
        .replace(
            "f = open(filename.replace('_ind', '') + '.arff', \"w\")",
            "f = open(output.replace('_ind', '') + '.arff', 'w')",
        )
        .replace(old_res_assign, f"RESULT_PATH = {str(leg_ti_out)!r}")
        .replace(
            "devsets_path = 'C:\\\\Users\\\\suare\\\\data\\\\tmp\\\\spy_seeds_minutes\\\\'",
            f"devsets_path = {str(leg_arff_out)!r}",
        )
        .replace(
            "input_path = 'C:\\\\Users\\\\suare\\\\data\\\\tmp\\\\spy_seeds_minutes\\\\'",
            f"input_path = {str(leg_arff_out)!r}",
        )
    )
    if not _has_java():
        shimmed_ti_src = shimmed_ti_src.replace("subprocess.call(command, stdout=f)", "pass")

    monkeypatch.chdir(leg_work)
    _load_legacy_module("src/create_ti.py", "legacy_ti_exec", lambda _: shimmed_ti_src)

    mod_ti_out = tmp_path / "mod_ti_out"
    mod_arff_out = tmp_path / "mod_arff_out"
    modern_ti.compute_indicators_for_file(
        file=str(leg_p20 / "spy_train.csv"),
        result_path=str(mod_ti_out),
        mode="",
        export_arff=_has_java(),
        arff_root=str(mod_arff_out),
        wekadev_libpath=str(WEKA_JAR),
    )

    df_leg_ti = pd.read_csv(leg_ti_out / "5m-level" / "20" / "spy_train_ind.csv")
    df_mod_ti = pd.read_csv(mod_ti_out / "5m-level" / "20" / "spy_train_ind.csv")
    pd.testing.assert_frame_equal(df_leg_ti, df_mod_ti, check_exact=True)

    if _has_java():
        assert (leg_arff_out / "5m-level" / "20" / "spy_train.arff").read_text(
            encoding="utf-8"
        ) == (mod_arff_out / "5m-level" / "20" / "spy_train.arff").read_text(encoding="utf-8")


@pytest.mark.skipif(not _git_has_baseline(), reason="Baseline commit 3503f05 not in git history")
def test_ab_parity_mahalanobis_seconds_quarterly(tmp_path: Path):
    legacy_mahab = _load_legacy_module(
        "src/select_mahab_series.py", "legacy_mahab_sec", _shim_mahab
    )
    modern_mahab = _load_src_module("select_mahab_series.py", "modern_mahab_sec")

    quant_dir = tmp_path / "quantquote" / "30s-level" / "S&P500"
    quant_dir.mkdir(parents=True, exist_ok=True)
    trading_dates = pd.read_csv(TRADING_DATES_CSV)["trading_dates"].astype(str)
    iso_dates = trading_dates.apply(lambda x: f"{x[6:10]}-{x[3:5]}-{x[:2]}")

    # Populate 2017-07, 2017-10, and all 4 quarters of 2018 to exercise compute_seconds() rolling.
    quarters = [
        ("2017-07", "2017-09-30"),
        ("2017-10", "2017-12-31"),
        ("2018-01", "2018-03-31"),
        ("2018-04", "2018-06-30"),
        ("2018-07", "2018-09-30"),
        ("2018-10", "2018-12-31"),
    ]
    for q_prefix, q_end in quarters:
        q_days = list(iso_dates[iso_dates.str.startswith(q_prefix)][:3])
        rows = []
        price = 210.0
        for d_idx, day in enumerate(q_days):
            times = pd.date_range(f"{day} 09:31:00", f"{day} 10:30:00", freq="30s")
            for t_idx, ts in enumerate(times):
                delta = (
                    (0.4 if t_idx % 2 == 0 else -0.4)
                    if d_idx == 0
                    else (-0.15 if d_idx == 1 else 0.18)
                )
                close_p = max(40.0, round(price + delta, 4))
                open_p = price
                rows.append(
                    {
                        "open": open_p,
                        "high": round(max(open_p, close_p) + 0.03, 4),
                        "low": round(min(open_p, close_p) - 0.03, 4),
                        "close": close_p,
                        "volume": float(400 + t_idx),
                        "datetime": str(ts),
                        "gap": 0.0,
                        "timestamp": int(ts.value // 10**9),
                    }
                )
                price = close_p
        pd.DataFrame(rows).to_csv(
            quant_dir / f"S&P500_[{q_prefix}-01_to_{q_end}]_no_missing_data.csv",
            sep=";",
            index=False,
        )

    leg_out = tmp_path / "leg_sec_seeds"
    mod_out = tmp_path / "mod_sec_seeds"
    sec_overrides = {
        "years_to_explore": ["2018"],
        "desired_length": 40,
        "desired_abs_mean_tresh": 0.05,
        "path": str(tmp_path / "quantquote") + "/",
        "lvl_str": "s",
        "resample": False,
    }
    legacy_mahab.config.update({**sec_overrides, "output_path": str(leg_out)})
    _, leg_files = legacy_mahab.compute_seconds()

    _, mod_files = modern_mahab.compute_seconds(
        {
            **modern_mahab.config,
            **sec_overrides,
            "output_path": str(mod_out),
            "trading_dates_path": str(TRADING_DATES_CSV),
        }
    )
    assert len(leg_files) == len(mod_files) == 20

    for period_id in range(1, 5):
        for fname in (
            "spy_devset.csv",
            "spy_train.csv",
            "spy_mahalanobis_state_1.csv",
            "spy_mahalanobis_state_2.csv",
            "spy_mahalanobis_state_3.csv",
        ):
            pd.testing.assert_frame_equal(
                pd.read_csv(leg_out / "30s-level" / str(period_id) / fname, sep=";"),
                pd.read_csv(mod_out / "30s-level" / str(period_id) / fname, sep=";"),
                check_exact=True,
            )
