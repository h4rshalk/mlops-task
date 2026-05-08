
import argparse
import json
import logging
import sys
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config. Raises ValueError on invalid config."""
    logger.info(f"Loading config from: {config_path}")

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("Config file is empty or invalid YAML.")

    required_fields = ["seed", "window", "version"]
    missing = [f for f in required_fields if f not in config]
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"Config 'version' must be a string, got: {type(config['version'])}")

    logger.info(
        f"Config loaded and validated — seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the CSV dataset. Raises on any issue."""
    logger.info(f"Loading dataset from: {input_path}")

    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        # Strip surrounding quotes from each line (file format has quoted rows)
        with open(input_file, "r") as f:
            content = f.read().replace('"', '')
        df = pd.read_csv(StringIO(content))
    except pd.errors.EmptyDataError:
        raise ValueError("Input CSV is empty.")
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Input CSV has no rows.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise ValueError("Column 'close' must contain numeric values.")

    null_count = df["close"].isnull().sum()
    if null_count > 0:
        logger.warning(f"Found {null_count} NaN values in 'close' column — they will be excluded from signals.")

    logger.info(f"Dataset loaded — rows={len(df)}, columns={list(df.columns)}")
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean of 'close' with given window.
    The first (window-1) rows will be NaN — excluded from signal computation.
    """
    logger.info(f"Computing rolling mean with window={window}")
    rm = df["close"].rolling(window=window, min_periods=window).mean()
    nan_rows = rm.isnull().sum()
    logger.info(
        f"Rolling mean computed — {nan_rows} initial rows excluded (NaN due to window size), "
        f"{len(rm) - nan_rows} rows used for signal computation"
    )
    return rm


def compute_signal(df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    Generate binary signal:
      signal = 1 if close > rolling_mean
      signal = 0 otherwise
    Rows where rolling_mean is NaN are excluded (signal = NaN).
    """
    logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")
    signal = pd.Series(np.nan, index=df.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (df["close"][valid_mask] > rolling_mean[valid_mask]).astype(int)
    ones = int(signal.sum())
    zeros = int(valid_mask.sum()) - ones
    logger.info(f"Signal generated — signal=1: {ones}, signal=0: {zeros}")
    return signal


def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    """Write metrics JSON to disk."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Metrics written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="MLOps Signal Generation Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"  --input    : {args.input}")
    logger.info(f"  --config   : {args.config}")
    logger.info(f"  --output   : {args.output}")
    logger.info(f"  --log-file : {args.log_file}")

    start_time = time.time()
    version = "unknown"

    try:
        config = load_config(args.config, logger)
        version = config["version"]

        np.random.seed(config["seed"])
        logger.info(f"Random seed set to {config['seed']}")

        df = load_dataset(args.input, logger)
        rolling_mean = compute_rolling_mean(df, config["window"], logger)
        signal = compute_signal(df, rolling_mean, logger)

        valid_signal = signal.dropna()
        rows_processed = len(df)
        signal_rate = round(float(valid_signal.mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}")

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success"
        }

        write_metrics(args.output, metrics, logger)
        logger.info("Job completed successfully")
        logger.info("=" * 60)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {type(e).__name__}: {e}", exc_info=True)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }
        try:
            write_metrics(args.output, error_metrics, logger)
        except Exception as write_err:
            logger.error(f"Failed to write error metrics: {write_err}")

        logger.info("Job ended with errors")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()