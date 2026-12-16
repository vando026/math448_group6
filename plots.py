"""Output for the UNH Monte Carlo forecast: console tables and figures.

Companion to main.py: main.py builds the episodes and the simulated paths, then
calls the functions here to report them.  The table functions print and return
nothing; each figure function writes one PNG and returns its filename.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def _clean(ax):
    """Grid behind the data, no top or right spine."""
    ax.grid(alpha=.25, lw=.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# =========================== console tables ================================

def episode_table(episodes, dropped, base_date, min_price):
    """Step 1: one row per drawdown episode, plus the ones excluded as penny prices."""
    print()
    print(f"Data: {len(episodes)} usable drop episodes (cutoff {base_date}; "
          f"{len(dropped)} excluded below ${min_price:.2f})")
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


def returns_table(episodes, ep_returns):
    """Step 2: daily-move statistics for each episode's return distribution."""
    print()
    print(f"{'window start':>13} {'window end':>12} {'days':>5} "
          f"{'mu/day':>9} {'sd/day':>8} {'worst day':>10} {'best day':>9} "
          f"{'whole window':>13}")
    for e, r in zip(episodes, ep_returns):
        total = e["close"].iloc[-1] / e["close"].iloc[0] - 1
        print(f"{str(e['date'].iloc[0].date()):>13} {str(e['date'].iloc[-1].date()):>12} "
              f"{len(r):5d} {r.mean():+9.5f} {r.std(ddof=1):8.5f} "
              f"{100 * (np.exp(r.min()) - 1):+9.1f}% {100 * (np.exp(r.max()) - 1):+8.1f}% "
              f"{100 * total:+12.1f}%")


def inverse_cdf_check(episode, returns, draw):
    """Sanity check: sampling through the inverse CDF should reproduce its input."""
    print()
    print(f"inverse-CDF check on episode {episode['date'].iloc[0].date()} "
          f"({len(draw):,} draws vs data):")
    print(f"   mean {draw.mean():+.5f} vs {returns.mean():+.5f}    "
          f"sd {draw.std(ddof=1):.5f} vs {returns.std(ddof=1):.5f}")


def forecast_table(paths, which_ep, episodes, base_price, base_date, forecast_date,
                   horizon_steps, n_paths):
    """Step 3: forecast percentiles overall, then split by the episode each path drew."""
    end = paths[:, -1]
    q = np.percentile(end, [5, 25, 50, 75, 95])

    print()
    print(f"Results: base {base_date} = ${base_price:.2f}, "
          f"{horizon_steps} trading steps to {forecast_date}, {n_paths:,} paths")
    print()
    print(f"{'':>12} {'p5':>9} {'p25':>9} {'median':>9} {'p75':>9} {'p95':>9} {'P(up)':>8}")
    print(f"{'two-stage':>12} {q[0]:9.2f} {q[1]:9.2f} {q[2]:9.2f} {q[3]:9.2f} {q[4]:9.2f} "
          f"{100 * np.mean(end > base_price):7.1f}%")

    print()
    print("split by which episode each path drew:")
    for k, e in enumerate(episodes):
        ek = paths[which_ep == k, -1]
        print(f"   {e['date'].iloc[0].date()}  n={ek.size:5d}  median ${np.median(ek):8.2f}  "
              f"P(up) {100 * np.mean(ek > base_price):5.1f}%")


def actual_so_far(obs, paths, base_price, horizon_steps):
    """Where the held-out actuals sit inside the simulation, if any have accrued yet."""
    if not len(obs):
        return
    last = obs["close"].iloc[-1]
    step = len(obs) - 1
    pct = 100 * np.mean(paths[:, min(step, horizon_steps - 1)] < last)
    print()
    print(f"actual so far: {obs['date'].iloc[-1].date()} = ${last:.2f} "
          f"({100 * (last / base_price - 1):+.1f}%), step {len(obs)} of {horizon_steps}")
    print(f"   that sits at the {pct:.0f}th percentile of the two-stage simulation")


# ================================ figures ==================================

def fan_chart(paths, base_price, obs, n_episodes, base_date, forecast_date,
              horizon_steps, outfile="monte_carlo_fan.png"):
    """Percentile fan of the simulated paths, with the held-out actuals on top."""
    steps = np.arange(1, horizon_steps + 1)
    # Approximate calendar dates for the x tick labels (business days, no holidays).
    fut_dates = pd.bdate_range(pd.Timestamp(base_date) + pd.Timedelta(days=1),
                               periods=horizon_steps)

    end = paths[:, -1]
    q = np.percentile(end, [5, 25, 50, 75, 95])

    fig, ax = plt.subplots(1, 1, figsize=(11, 6))

    p5, p25, p50, p75, p95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(steps, p5, p95, color=ORANGE, alpha=.16, lw=0, label="90% interval")
    ax.fill_between(steps, p25, p75, color=ORANGE, alpha=.30, lw=0, label="50% interval")
    ax.plot(steps, p50, color=ORANGE, lw=2, label="median path")
    ax.axhline(base_price, color=MUTED, lw=1, ls=":", label=f"base ${base_price:.0f}")

    # What actually happened since the base date -- held out of the model.
    if len(obs):
        ax.plot(np.arange(1, len(obs) + 1), obs["close"].to_numpy(),
                color=INK, lw=1.8, label="actual (held out)")

    ax.set_xlabel(f"trading days after {base_date}")
    ax.set_ylabel("UNH close (USD)")
    ax.set_ylim(0, 1100)
    _clean(ax)
    tick = np.arange(0, horizon_steps, 63)
    ax.set_xticks(tick)
    ax.set_xticklabels([fut_dates[i].strftime("%b %Y") for i in tick])
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    fig.suptitle(f"UNH forecast to {forecast_date}:  median ${np.median(end):.0f},  "
                 f"50% ${q[1]:.0f}-${q[3]:.0f},  P(up) {100 * np.mean(end > base_price):.0f}%",
                 fontsize=13)
    fig.text(.5, .015,
             f"Each path commits to one of {n_episodes} historical 30%-drawdown episodes, then draws daily\n"
             "moves from it by inverse-CDF sampling. Episodes condition on a drop having happened;\n"
             "i.i.d. sampling discards volatility clustering, so short-horizon bands are too narrow.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=[0, .09, 1, 1])
    fig.savefig(outfile, dpi=150)
    plt.close()
    return outfile


def spaghetti(paths, dat, obs, base_price, n_episodes, base_date, forecast_date,
              horizon_steps, n_show=None, outfile="simulated_paths.png"):
    """Every simulated path drawn individually, over the observed 2026 prices."""
    n_show = len(paths) if n_show is None else n_show

    # Ink per pixel scales with the number of overlapping lines, so alpha has to come
    # down by the same factor the path count went up, or 10,000 lines composite into
    # a solid block.  At 1,000 paths alpha=.06 was right; at 10,000 it is ~.006.
    show_alpha = .006 * (10_000 / n_show)

    # x axis is the TRADING STEP, not the calendar date, with step 0 at the base
    # date.  A calendar axis puts four one-day gaps then a three-day weekend gap,
    # repeating weekly, so the ink from 10,000 overlapping lines pulses with a
    # five-day period and the cloud comes out covered in vertical stripes that look
    # like real structure.  Equal spacing removes it.  Tick labels are still dates.
    obs_dates = obs["date"].to_numpy()
    n_obs = len(obs_dates)
    tail = pd.bdate_range(obs["date"].iloc[-1] + pd.Timedelta(days=1),
                          periods=horizon_steps - n_obs)
    sim_dates = np.concatenate([obs_dates, tail.to_numpy()])   # for the tick labels

    # Observed 2026 so far, including the months before the base date.  Those earlier
    # days get negative step numbers so the base date lines up at 0.
    obs_2026 = dat[dat["date"] >= "2026-01-01"].reset_index(drop=True)
    i_base   = int(obs_2026.index[obs_2026["date"] == pd.Timestamp(base_date)][0])
    obs_x    = np.arange(len(obs_2026)) - i_base
    sim_x    = np.arange(1, horizon_steps + 1)

    show = paths[:n_show]

    fig, ax = plt.subplots(1, 1, figsize=(14, 7))

    # One LineCollection instead of 10,000 separate Line2D objects.  ax.plot would
    # build an artist per path and take minutes; this draws in about a second.
    segs = np.stack([np.broadcast_to(sim_x.astype(float), show.shape), show], axis=-1)
    ax.add_collection(LineCollection(segs, colors="0.55", linewidths=.4,
                                     alpha=show_alpha))
    ax.plot([], [], color="0.55", lw=1, label=f"{n_show:,} simulated paths")

    ax.plot(sim_x, np.median(paths, axis=0), color=ORANGE, lw=2.2,
            label="simulated median")
    ax.plot(obs_x, obs_2026["close"].to_numpy(), color="black", lw=2.2,
            label="observed (actual)")
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.annotate(f"base {base_date}\n${base_price:.2f}",
                xy=(0, base_price), xytext=(12, -46),
                textcoords="offset points", fontsize=9, color=MUTED)

    ax.set_ylim(0, 1200)
    ax.set_xlim(obs_x[0], horizon_steps)
    ax.set_ylabel("UNH close (USD)")
    _clean(ax)

    # Label roughly every two months of trading days, in both directions from base.
    ticks = np.concatenate([np.arange(0, obs_x[0], -42)[::-1][:-1],
                            np.arange(0, horizon_steps + 1, 42)])
    ax.set_xticks(ticks)
    ax.set_xticklabels([
        (obs_2026["date"].iloc[t + i_base] if t <= 0 else pd.Timestamp(sim_dates[t - 1])
         ).strftime("%b %Y") for t in ticks])
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title(f"UNH: {n_show:,} simulated price paths from {base_date} to {forecast_date}, "
                 f"with observed 2026 prices",
                 fontsize=13, loc="left")
    fig.text(.5, .01,
             f"Paths are two-stage: each commits to one of {n_episodes} historical 30%-drawdown "
             "episodes, then draws daily moves from that episode by inverse-CDF sampling. "
             "Observed data after the base date was held out of the model.",
             ha="center", fontsize=8, color=MUTED)
    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, .09, 1, 1])
    fig.savefig(outfile, dpi=150)
    plt.close()
    return outfile


def freqdist(episode, returns, horizon_days, n_bins=50, outfile=None):
    """Histogram and empirical CDF of one episode's daily log returns."""
    name = episode["date"].iloc[0].date()
    outfile = f"freqdist_{name}.png" if outfile is None else outfile

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: the frequency distribution (histogram) of daily log returns.
    axes[0].hist(returns, bins=n_bins, color=ORANGE, alpha=.85,
                 edgecolor="white", linewidth=.5)
    axes[0].axvline(0, color=MUTED, lw=1, ls=":")
    axes[0].axvline(returns.mean(), color=INK, lw=1.5,
                    label=f"mean {returns.mean():+.4f}")
    axes[0].set_xlabel("daily log return")
    axes[0].set_ylabel("frequency (days)")
    axes[0].set_title(f"Frequency distribution, {len(returns)} daily moves",
                      fontsize=11, loc="left", color=INK)
    axes[0].legend(frameon=False, fontsize=9)

    # Right: the empirical CDF -- the curve the simulation inverts.
    xs = np.sort(returns)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    axes[1].step(xs, ys, color=ORANGE, lw=1.8, where="post")
    axes[1].set_xlabel("daily log return")
    axes[1].set_ylabel("cumulative probability")

    for ax in axes:
        _clean(ax)

    fig.suptitle(f"UNH daily moves in the {horizon_days} days after the {name} drop",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close()
    return outfile
