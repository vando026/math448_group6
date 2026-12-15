import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from numpy.polynomial import Polynomial
import numpy as np
import pandas as pd
import os

"""
Project Statement: We are interested in forecasting the stock price movement for UnitedHealth Group Incorporated(UNH) on Apr 30, 2027. Our initial stock price (base) will be based on the closing price on Apr/01, 2026. Given the inherent uncertainty in the market, we may provide an estimated price range instead of a single value, or you can just forecast whether the stock price is up or down.
"""

dat = pd.read_csv("unh_daily_raw.csv", parse_dates=["date"])
dat["date"] = pd.to_datetime(dat["date"], dayfirst=False)
dat = dat[["date", "close"]].sort_values("date").reset_index(drop=True)

# ---- Step 1: find each major drop, and take the 394 days that follow it ----

DROP_THRESHOLD = 0.30        # a "major drop" = closing 30% below the running peak
REARM_LEVEL    = 0.10        # no new episode until back within 10% of the peak
HORIZON_DAYS   = 394         # calendar days from 2026-04-01 to 2027-04-30
BASE_DATE      = "2026-04-01"   # forecast base price date (project statement)
forecast_date  = "2027-04-30"   # date we are forecasting to
MIN_PRICE      = 1.00        # liquidity filter -- see note below


def find_drop_dates(d, threshold=DROP_THRESHOLD, rearm=REARM_LEVEL, cutoff=None):
    """Dates on which the stock FIRST closed `threshold` below its running peak.

    After a trigger the episode stays "open" and cannot fire again until the
    drawdown recovers to within `rearm` of the peak.  Without that rule a single
    long decline (such as 2008-2013) re-triggers over and over and gets counted
    as several separate drops.

    Only data up to `cutoff` is used, so nothing after the forecast base date
    can leak into the model.
    """
    d = d.sort_values("date").reset_index(drop=True)
    if cutoff is not None:
        d = d[d["date"] <= pd.Timestamp(cutoff)].reset_index(drop=True)

    close    = d["close"].to_numpy()
    peak     = np.maximum.accumulate(close)   # highest close seen so far
    drawdown = close / peak - 1.0             # 0 at a new high, negative below it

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


# Keep only episodes whose full 394-day window closed before the base date --
# otherwise the window would reach past the point the forecast starts from.
drop_dates = [
    t for t in find_drop_dates(dat, cutoff=BASE_DATE)
    if t + pd.Timedelta(days=HORIZON_DAYS) <= pd.Timestamp(BASE_DATE)
]
all_episodes = [get_episode(dat, t) for t in drop_dates]

# Liquidity filter.  Before 1987 UNH traded under $0.35 (split-adjusted) and was
# quoted in eighths, so the close did not move at all on 21-29% of days -- a
# stale-price artifact, not real calm.  Every episode from 1993 on has under 7%
# such days.  Those early windows describe a thinly traded microcap, not a
# mega-cap, so we exclude them on price rather than on the results they give.
episodes = [e for e in all_episodes if e["close"].iloc[0] >= MIN_PRICE]
dropped  = [e for e in all_episodes if e["close"].iloc[0] <  MIN_PRICE]

print()
print(f"Method 2 -- {len(episodes)} usable drop episodes (cutoff {BASE_DATE}; "
      f"{len(dropped)} excluded below ${MIN_PRICE:.2f})")
print(f"{'trigger':>12} {'end':>12} {'rows':>5} {'start $':>9} {'end $':>9} "
      f"{'move':>9} {'zero days':>10}")
for e in episodes:
    r = np.diff(np.log(e["close"].to_numpy()))
    print(f"{str(e['date'].iloc[0].date()):>12} {str(e['date'].iloc[-1].date()):>12} "
          f"{len(e):5d} {e['close'].iloc[0]:9.2f} {e['close'].iloc[-1]:9.2f} "
          f"{100 * (e['close'].iloc[-1] / e['close'].iloc[0] - 1):+8.1f}% "
          f"{100 * np.mean(np.abs(r) < 1e-12):9.1f}%")
for e in dropped:
    print(f"{str(e['date'].iloc[0].date()):>12} {'':>12} {'':>5} {e['close'].iloc[0]:9.2f} "
          f"{'':>9} {'':>9}   EXCLUDED")


# ---- Step 2: frequency distribution of daily moves, and its inverse CDF ----

N_BINS = 50          # only for the histogram figure, not for sampling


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


ep_returns       = [episode_logreturns(e) for e in episodes]
F_inv_by_episode = [make_inverse_cdf(r) for r in ep_returns]   # one CDF per episode

# Episode summary.  Each row covers the HORIZON_DAYS window that starts on the
# day the stock first closed 30% below its peak.  "worst/best day" are the most
# extreme SINGLE days inside that window, shown as percent moves rather than
# log returns; the sampler can never draw outside that range for that episode.
print()
print(f"{'window start':>13} {'window end':>12} {'days':>5} "
      f"{'mu/day':>9} {'sd/day':>8} {'worst day':>10} {'best day':>9} {'whole window':>13}")
for e, r in zip(episodes, ep_returns):
    total = e["close"].iloc[-1] / e["close"].iloc[0] - 1
    print(f"{str(e['date'].iloc[0].date()):>13} {str(e['date'].iloc[-1].date()):>12} "
          f"{len(r):5d} {r.mean():+9.5f} {r.std(ddof=1):8.5f} "
          f"{100 * (np.exp(r.min()) - 1):+9.1f}% {100 * (np.exp(r.max()) - 1):+8.1f}% "
          f"{100 * total:+12.1f}%")

# Sanity check: sampling through the inverse CDF should reproduce its input.
_r = ep_returns[0]
_draw = make_inverse_cdf(_r)(np.random.default_rng(0).random(200_000))
print()
print(f"inverse-CDF check on episode {episodes[0]['date'].iloc[0].date()} "
      f"(200k draws vs data):")
print(f"   mean {_draw.mean():+.5f} vs {_r.mean():+.5f}    "
      f"sd {_draw.std(ddof=1):.5f} vs {_r.std(ddof=1):.5f}")



# ---- Step 3: Monte Carlo forward from the base price ----------------------

N_PATHS = 10_000
SEED    = 12345

base_price = float(dat.loc[dat["date"] == pd.Timestamp(BASE_DATE), "close"].iloc[0])
# Horizon in TRADING steps: the episodes all span 394 calendar days, so their
# length is the right count of trading days for the same calendar window.
HORIZON_STEPS = int(np.median([len(r) for r in ep_returns]))

rng = np.random.default_rng(SEED)


def simulate_two_stage(n_paths=N_PATHS, steps=HORIZON_STEPS):
    """Each path commits to ONE historical episode, then samples only from it.

    Drawing the episode once per path (not once per day) is the whole point:
    re-drawing every day would just reproduce one pooled mixture distribution.
    Committing keeps each path a coherent scenario -- "this recovery behaves
    like 2008" -- so the spread BETWEEN episodes survives into the bands.

    Pooling every episode into one distribution instead would treat all 2,180
    daily returns as independent observations, when there are really only 8
    independent episodes.  That understates the uncertainty that matters.
    """
    which = rng.integers(0, len(F_inv_by_episode), size=n_paths)
    r = np.empty((n_paths, steps))
    for k, F_inv in enumerate(F_inv_by_episode):
        rows = np.flatnonzero(which == k)
        if rows.size:
            r[rows] = F_inv(rng.random((rows.size, steps)))
    return base_price * np.exp(np.cumsum(r, axis=1)), which


paths_two, which_ep = simulate_two_stage()

print()
print(f"Step 3: base {BASE_DATE} = ${base_price:.2f}, "
      f"{HORIZON_STEPS} trading steps to {forecast_date}, {N_PATHS:,} paths")
print()
_end = paths_two[:, -1]
_q = np.percentile(_end, [5, 25, 50, 75, 95])
print(f"{'':>12} {'p5':>9} {'p25':>9} {'median':>9} {'p75':>9} {'p95':>9} {'P(up)':>8}")
print(f"{'two-stage':>12} {_q[0]:9.2f} {_q[1]:9.2f} {_q[2]:9.2f} {_q[3]:9.2f} {_q[4]:9.2f} "
      f"{100 * np.mean(_end > base_price):7.1f}%")

print()
print("split by which episode each path drew:")
for k, e in enumerate(episodes):
    end = paths_two[which_ep == k, -1]
    print(f"   {e['date'].iloc[0].date()}  n={end.size:5d}  median ${np.median(end):8.2f}  "
          f"P(up) {100 * np.mean(end > base_price):5.1f}%")

# What has actually happened since the base date (not used to build the model).
obs = dat[dat["date"] > pd.Timestamp(BASE_DATE)].reset_index(drop=True)
if len(obs):
    last = obs["close"].iloc[-1]
    step = len(obs) - 1
    pct = 100 * np.mean(paths_two[:, min(step, HORIZON_STEPS - 1)] < last)
    print()
    print(f"actual so far: {obs['date'].iloc[-1].date()} = ${last:.2f} "
          f"({100 * (last / base_price - 1):+.1f}%), step {len(obs)} of {HORIZON_STEPS}")
    print(f"   that sits at the {pct:.0f}th percentile of the two-stage simulation")

# ---- Step 4: fan chart ----------------------------------------------------

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"

steps = np.arange(1, HORIZON_STEPS + 1)
# Approximate calendar dates for the x tick labels (business days, no holidays).
fut_dates = pd.bdate_range(pd.Timestamp(BASE_DATE) + pd.Timedelta(days=1),
                           periods=HORIZON_STEPS)

fig, ax = plt.subplots(1, 1, figsize=(11, 6))

p5, p25, p50, p75, p95 = np.percentile(paths_two, [5, 25, 50, 75, 95], axis=0)
ax.fill_between(steps, p5, p95, color=ORANGE, alpha=.16, lw=0, label="90% interval")
ax.fill_between(steps, p25, p75, color=ORANGE, alpha=.30, lw=0, label="50% interval")
ax.plot(steps, p50, color=ORANGE, lw=2, label="median path")
ax.axhline(base_price, color=MUTED, lw=1, ls=":", label=f"base ${base_price:.0f}")

# What actually happened since the base date -- held out of the model.
if len(obs):
    ax.plot(np.arange(1, len(obs) + 1), obs["close"].to_numpy(),
            color=INK, lw=1.8, label="actual (held out)")

ax.set_xlabel(f"trading days after {BASE_DATE}")
ax.set_ylabel("UNH close (USD)")
ax.set_ylim(0, 1100)
ax.grid(alpha=.25, lw=.6)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
tick = np.arange(0, HORIZON_STEPS, 63)
ax.set_xticks(tick)
ax.set_xticklabels([fut_dates[i].strftime("%b %Y") for i in tick])
ax.legend(frameon=False, fontsize=9, loc="upper left")

fig.suptitle(f"UNH forecast to {forecast_date}:  median ${np.median(_end):.0f},  "
             f"50% ${_q[1]:.0f}-${_q[3]:.0f},  P(up) {100 * np.mean(_end > base_price):.0f}%",
             fontsize=13)
fig.text(.5, .015,
         f"Each path commits to one of {len(episodes)} historical 30%-drawdown episodes, then draws daily\n"
         "moves from it by inverse-CDF sampling. Episodes condition on a drop having happened;\n"
         "i.i.d. sampling discards volatility clustering, so short-horizon bands are too narrow.",
         ha="center", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, .09, 1, 1])
fig.savefig("monte_carlo_fan.png", dpi=150)
plt.close()
print()
print("wrote monte_carlo_fan.png")

# ---- Step 5: spaghetti plot of individual simulated paths -----------------

N_SHOW = N_PATHS    # how many individual paths to draw (all of them)

# Ink per pixel scales with the number of overlapping lines, so alpha has to come
# down by the same factor the path count went up, or 10,000 lines composite into
# a solid block.  At 1,000 paths alpha=.06 was right; at 10,000 it is ~.006.
SHOW_ALPHA = .006

# x axis is the TRADING STEP, not the calendar date, with step 0 at the base
# date.  A calendar axis puts four one-day gaps then a three-day weekend gap,
# repeating weekly, so the ink from 10,000 overlapping lines pulses with a
# five-day period and the cloud comes out covered in vertical stripes that look
# like real structure.  Equal spacing removes it.  Tick labels are still dates.
obs_dates = obs["date"].to_numpy()
n_obs = len(obs_dates)
tail = pd.bdate_range(obs["date"].iloc[-1] + pd.Timedelta(days=1),
                      periods=HORIZON_STEPS - n_obs)
sim_dates = np.concatenate([obs_dates, tail.to_numpy()])   # for the tick labels

# Observed 2026 so far, including the months before the base date.  Those earlier
# days get negative step numbers so the base date lines up at 0.
obs_2026 = dat[dat["date"] >= "2026-01-01"].reset_index(drop=True)
i_base   = int(obs_2026.index[obs_2026["date"] == pd.Timestamp(BASE_DATE)][0])
obs_x    = np.arange(len(obs_2026)) - i_base
sim_x    = np.arange(1, HORIZON_STEPS + 1)

show = paths_two[:N_SHOW]

fig, ax = plt.subplots(1, 1, figsize=(14, 7))

# One LineCollection instead of 10,000 separate Line2D objects.  ax.plot would
# build an artist per path and take minutes; this draws in about a second.
_segs = np.stack([np.broadcast_to(sim_x.astype(float), show.shape), show], axis=-1)
ax.add_collection(LineCollection(_segs, colors="0.55", linewidths=.4,
                                 alpha=SHOW_ALPHA))
ax.plot([], [], color="0.55", lw=1, label=f"{N_SHOW:,} simulated paths")

ax.plot(sim_x, np.median(paths_two, axis=0), color=ORANGE, lw=2.2,
        label="simulated median")
ax.plot(obs_x, obs_2026["close"].to_numpy(), color="black", lw=2.2,
        label="observed (actual)")
ax.axvline(0, color=MUTED, lw=1, ls="--")
ax.annotate(f"base {BASE_DATE}\n${base_price:.2f}",
            xy=(0, base_price), xytext=(12, -46),
            textcoords="offset points", fontsize=9, color=MUTED)

ax.set_ylim(0, 1200)
ax.set_xlim(obs_x[0], HORIZON_STEPS)
ax.set_ylabel("UNH close (USD)")
ax.grid(alpha=.25, lw=.6)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

# Label roughly every two months of trading days, in both directions from base.
_ticks = np.concatenate([np.arange(0, obs_x[0], -42)[::-1][:-1],
                         np.arange(0, HORIZON_STEPS + 1, 42)])
ax.set_xticks(_ticks)
ax.set_xticklabels([
    (obs_2026["date"].iloc[t + i_base] if t <= 0 else pd.Timestamp(sim_dates[t - 1])
     ).strftime("%b %Y") for t in _ticks])
ax.legend(frameon=False, fontsize=10, loc="upper left")
ax.set_title(f"UNH: {N_SHOW:,} simulated price paths from {BASE_DATE} to {forecast_date}, "
             f"with observed 2026 prices",
             fontsize=13, loc="left")
fig.text(.5, .01,
         f"Paths are two-stage: each commits to one of {len(episodes)} historical 30%-drawdown "
         "episodes, then draws daily moves from that episode by inverse-CDF sampling. "
         "Observed data after the base date was held out of the model.",
         ha="center", fontsize=8, color=MUTED)
fig.autofmt_xdate()
fig.tight_layout(rect=[0, .09, 1, 1])
fig.savefig("simulated_paths.png", dpi=150)
plt.close()
print("wrote simulated_paths.png")

# ---- Step 6: frequency distribution for the first episode -----------------

ep0      = episodes[0]
r0       = ep_returns[0]
ep0_name = ep0["date"].iloc[0].date()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# Left: the frequency distribution (histogram) of daily log returns.
axes[0].hist(r0, bins=N_BINS, color=ORANGE, alpha=.85,
             edgecolor="white", linewidth=.5)
axes[0].axvline(0, color=MUTED, lw=1, ls=":")
axes[0].axvline(r0.mean(), color=INK, lw=1.5, label=f"mean {r0.mean():+.4f}")
axes[0].set_xlabel("daily log return")
axes[0].set_ylabel("frequency (days)")
axes[0].set_title(f"Frequency distribution, {len(r0)} daily moves",
                  fontsize=11, loc="left", color=INK)
axes[0].legend(frameon=False, fontsize=9)

# Right: the empirical CDF -- the curve the simulation inverts.
xs = np.sort(r0)
ys = np.arange(1, len(xs) + 1) / len(xs)
axes[1].step(xs, ys, color=ORANGE, lw=1.8, where="post")
axes[1].set_xlabel("daily log return")
axes[1].set_ylabel("cumulative probability")

for ax in axes:
    ax.grid(alpha=.25, lw=.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

fig.suptitle(f"UNH daily moves in the {HORIZON_DAYS} days after the {ep0_name} drop",  fontsize=12)
fig.tight_layout()
fig.savefig(f"freqdist_{ep0_name}.png", dpi=150)
plt.close()
print(f"wrote freqdist_{ep0_name}.png")
