# math448_group6

Monte Carlo forecast of the UnitedHealth Group (UNH) closing price on
2027-04-30, taking the close on 2026-04-01 as the base price.

## Getting the code

Clone the repository. Use HTTPS unless you have already added an SSH key to
your GitHub account:

```bash
git clone https://github.com/vando026/math448_group6.git
cd math448_group6
```

With an SSH key set up:

```bash
git clone git@github.com:vando026/math448_group6.git
cd math448_group6
```

If you already have a clone, pull the latest commits instead:

```bash
cd math448_group6
git pull origin main
```

The price history (`unh_daily_raw.csv`, 10,620 daily rows from 1984-10-17 to
2026-12-11) is committed, so there is nothing else to download.

## Requirements

Python 3.11 or newer with `numpy`, `pandas` and `matplotlib`. If you do not
already have them:

```bash
pip install numpy pandas matplotlib
```

Versions this was last run on: Python 3.11.15, numpy 2.4.3, pandas 3.0.2,
matplotlib 3.10.8.

## Running the model

`main.py` reads the CSV by relative path, so **run it from the repository
directory**:

```bash
cd math448_group6
python main.py
```

On a Mac where `python` is not on the path, or where the default Python has no
pandas, give the interpreter explicitly — for example a conda environment:

```bash
~/miniforge3/envs/py311/bin/python main.py
```

The run takes a few seconds. It prints the episode tables, the forecast
percentiles and the per-episode breakdown to the terminal, and writes three
figures into the current directory:

| File | What it shows |
|---|---|
| `monte_carlo_fan.png` | fan chart of the 50% and 90% forecast intervals to 2027-04-30 |
| `simulated_paths.png` | 1,000 individual simulated price paths against observed 2026 prices |
| `freqdist_1993-02-19.png` | histogram and empirical CDF of daily moves for the first episode |

Running it again overwrites those three files. The random seed is fixed
(`SEED = 12345` in `main.py`), so repeated runs reproduce the same numbers.

## Settings worth knowing

All near the top of `main.py`:

| Constant | Value | Meaning |
|---|---|---|
| `DROP_THRESHOLD` | `0.30` | a "major drop" is a close 30% below the running peak |
| `REARM_LEVEL` | `0.10` | no new episode until the price recovers to within 10% of the peak |
| `HORIZON_DAYS` | `394` | calendar days from 2026-04-01 to 2027-04-30 |
| `BASE_DATE` | `2026-04-01` | date of the base price |
| `MIN_PRICE` | `1.00` | excludes pre-1987 episodes, when the stock was quoted in eighths under $0.35 |
| `N_PATHS` | `10_000` | simulated paths |
| `SEED` | `12345` | random seed |
