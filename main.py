import numpy as np
import pandas as pd

import plots   # all tables and figures live in plots.py

"""
Project Statement: We are interested in forecasting the stock price movement for
UnitedHealth Group Incorporated(UNH) on Apr 30, 2027. Our initial stock price (base) will
be based on the closing price on Apr/01, 2026. Given the inherent uncertainty in the
market, we may provide an estimated price range instead of a single value, or you can just
forecast whether the stock price is up or down.
"""

DROP_THRESHOLD = 0.30        # a "major drop" = closing 30% below the running peak
REARM_LEVEL    = 0.10        # no new episode until back within 10% of the peak
HORIZON_DAYS   = 394         # calendar days from 2026-04-01 to 2027-04-30
BASE_DATE      = "2026-04-01"   # forecast base price date (project statement)
forecast_date  = "2027-04-30"   # date we are forecasting to
MIN_PRICE      = 1.00        # Set $ amount for minimum price
N_BINS = 50          # only for the histogram figure, not for sampling
N_PATHS = 10_000
SEED    = 12345

## data ships with the repo
dat = pd.read_csv("unh_daily_raw.csv", parse_dates=["date"])
dat["date"] = pd.to_datetime(dat["date"], dayfirst=False)
dat = dat[["date", "close"]].sort_values("date").reset_index(drop=True)


def find_drop_dates(d, threshold=DROP_THRESHOLD, rearm=REARM_LEVEL, cutoff=None):
    """Dates on which the stock FIRST closed `threshold` below its running peak.
    After a trigger the episode stays "open" and cannot fire again until the
    drawdown recovers to within `rearm` of the peak.  Without that rule a single
    long decline (such as 2008-2013) re-triggers over and over and gets counted
    as several separate drops. Only data up to `cutoff` is used, so nothing after 
    the forecast base date can leak into the model.
    """
    d = d.sort_values("date").reset_index(drop=True)
    if cutoff is not None:
        d = d[d["date"] <= pd.Timestamp(cutoff)].reset_index(drop=True)
    close    = d["close"].to_numpy()
    peak     = np.maximum.accumulate(close)   
    drawdown = close / peak - 1.0            
    dates, armed = [], True
    for i in range(len(d)):
        if armed and drawdown[i] <= -threshold:
            dates.append(d["date"].iloc[i])
            armed = False
        elif not armed and drawdown[i] > -rearm:
            armed = True
    return dates


def get_episode(d, start, horizon_days=HORIZON_DAYS):
    """Dates and closes from `start` through `horizon_days` calendar days later."""
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=horizon_days)
    w = d[(d["date"] >= t0) & (d["date"] <= t1)]
    return w[["date", "close"]].reset_index(drop=True)


def episode_logreturns(e):
    """Daily log returns inside one episode.  log(P_t / P_{t-1})."""
    return np.diff(np.log(e["close"].to_numpy()))


def make_inverse_cdf(returns):
    """Inverse CDF (quantile function) of an empirical return distribution.

    Inverse-transform sampling: draw u ~ Uniform(0,1) and return the value whose
    cumulative probability is u.  np.quantile interpolates between the sorted
    observations, which IS the empirical inverse CDF.

    A binned version (np.histogram -> cumsum -> np.interp on the bin edges) is
    the same idea, but the bin width biases the result: at 50 bins the sampled
    mean came out +0.00042/day too high, which compounds to +12% over the
    394-day forecast.  The bias does not shrink reliably with more bins, so we
    interpolate between the data points instead of between bin edges.
    """
    sorted_returns = np.sort(returns)
    def F_inv(u):
        return np.quantile(sorted_returns, u, method="linear")
    return F_inv


def simulate_two_stage(n_paths=N_PATHS, steps=None):
    """Each path commits to ONE historical episode, then samples only from it.

    Drawing the episode once per path (not once per day) is the whole point:
    re-drawing every day would just reproduce one pooled mixture distribution.
    Committing keeps each path a coherent scenario -- "this recovery behaves
    like 2008" -- so the spread BETWEEN episodes survives into the bands.

    Pooling every episode into one distribution instead would treat all 2,180
    daily returns as independent observations, when there are really only 8
    independent episodes.  That understates the uncertainty that matters.
    """
    steps = HORIZON_STEPS if steps is None else steps   # set below, after the episodes
    which = rng.integers(0, len(F_inv_by_episode), size=n_paths)
    r = np.empty((n_paths, steps))
    for k, F_inv in enumerate(F_inv_by_episode):
        rows = np.flatnonzero(which == k)
        if rows.size:
            r[rows] = F_inv(rng.random((rows.size, steps)))
    return base_price * np.exp(np.cumsum(r, axis=1)), which

# ---- Step 1: find each major drop, and take the 394 days that follow it ----
# Keep only episodes whose full 394-day window closed before the base date --
# otherwise the window would reach past the point the forecast starts from.
drop_dates = [
    t for t in find_drop_dates(dat, cutoff=BASE_DATE)
    if t + pd.Timedelta(days=HORIZON_DAYS) <= pd.Timestamp(BASE_DATE)
]
all_episodes = [get_episode(dat, t) for t in drop_dates]

episodes = [e for e in all_episodes if e["close"].iloc[0] >= MIN_PRICE]
dropped  = [e for e in all_episodes if e["close"].iloc[0] <  MIN_PRICE]

# ---- Step 2: frequency distribution of daily moves, and its inverse CDF ----
ep_returns       = [episode_logreturns(e) for e in episodes]
F_inv_by_episode = [make_inverse_cdf(r) for r in ep_returns]   # one CDF per episode

# Sanity check: sampling through the inverse CDF should reproduce its input.
_draw = F_inv_by_episode[0](np.random.default_rng(0).random(200_000))

# ---- Step 3: Monte Carlo forward from the base price ----------------------
base_price = float(dat.loc[dat["date"] == pd.Timestamp(BASE_DATE), "close"].iloc[0])
# Horizon in TRADING steps: the episodes all span 394 calendar days, so their
# length is the right count of trading days for the same calendar window.
HORIZON_STEPS = int(np.median([len(r) for r in ep_returns]))

rng = np.random.default_rng(SEED)

paths_two, which_ep = simulate_two_stage()


# ---- Steps 4-6: figures (drawn by plots.py) -------------------------------

plots.returns_table(episodes, ep_returns)

plots.inverse_cdf_check(episodes[0], ep_returns[0], _draw)

plots.episode_table(episodes, dropped,
    base_date=BASE_DATE, min_price=MIN_PRICE)

plots.forecast_table(paths_two, which_ep, episodes, base_price,
    base_date=BASE_DATE, forecast_date=forecast_date,
    horizon_steps=HORIZON_STEPS, n_paths=N_PATHS)


# What has actually happened since the base date (not used to build the model).
obs = dat[dat["date"] > pd.Timestamp(BASE_DATE)].reset_index(drop=True)
plots.actual_so_far(obs, paths_two, base_price, horizon_steps=HORIZON_STEPS)

plots.fan_chart(paths_two, base_price, obs, len(episodes),
    base_date=BASE_DATE, forecast_date=forecast_date,
    horizon_steps=HORIZON_STEPS)

plots.spaghetti(paths_two, dat, obs, base_price, len(episodes),
    base_date=BASE_DATE, forecast_date=forecast_date,
    horizon_steps=HORIZON_STEPS)

plots.freqdist(episodes[0], ep_returns[0],
    horizon_days=HORIZON_DAYS, n_bins=N_BINS)
