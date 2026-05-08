# MLOps Signal Generation Pipeline

A minimal MLOps-style batch job that loads OHLCV market data, computes a rolling mean on the `close` column, generates a binary trading signal, and outputs structured metrics — fully Dockerized for one-command reproducibility.

---

## Project Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Configuration (seed, window, version)
├── data.csv         # Input OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md        # This file
```

---

## Local Run Instructions

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

This will:
- Print the metrics JSON to stdout
- Write `metrics.json` with the full output
- Write `run.log` with detailed execution logs

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Prints the metrics JSON to stdout
- Exits with code `0` on success, non-zero on failure

---

## Configuration (`config.yaml`)

| Field     | Type    | Description                          |
|-----------|---------|--------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility |
| `window`  | int     | Rolling mean window size             |
| `version` | string  | Pipeline version label               |

---

## Signal Logic

1. **Rolling mean** is computed on `close` using the configured `window`.  
   - The first `window - 1` rows produce `NaN` and are **excluded** from signal computation.
2. **Signal** for each valid row:
   - `signal = 1` if `close > rolling_mean`
   - `signal = 0` otherwise
3. **`signal_rate`** = mean of all valid signal values

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 43,
  "seed": 42,
  "status": "success"
}
```

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

> Metrics are always written — even on failure.

---

## Reproducibility

All runs with the same `config.yaml` and `data.csv` produce identical outputs. The seed is set via `numpy.random.seed(seed)` at startup.