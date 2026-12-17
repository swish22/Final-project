"""Matched-window maker quote transfer. Run from btc5m after collect.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import root, sample

OUT = Path("output/transfer")
OUT.mkdir(exist_ok=True, parents=True)
VENUES = ["Spot", "Perp", "PM"]
SPLIT = "2026-07-21"
# Grids are experimental conventions, not estimates of exchange rules.
GRID = {"PM": 0.01, "Spot": 0.01, "Perp": 0.1}
RULES = [
    (kind, k)
    for kind in ["fixed", "rolling", "quiet", "capped", "external"]
    for k in [0.5, 1, 1.5, 2, 3]
]
CASES = {
    "base": (0, False, 5),
    "strict": (0, True, 5),
    "delay": (1, False, 5),
    "short": (0, False, 1),
    "long": (0, False, 15),
}


def seconds(df, start):
    # Bin i contains prints in [i,i+1). Last price before i is known at i.
    sec = np.floor(df.t.to_numpy() - start).astype(int)
    ok = (sec >= 0) & (sec < 300)
    s = sec[ok]
    p = df.p.to_numpy()[ok]
    buy = df.buy.to_numpy()[ok].astype(bool)
    assert np.all(np.diff(s) >= 0) and np.isfinite(p).all() and (p > 0).all()
    last = np.full(300, np.nan)
    high = np.full(300, -np.inf)
    low = np.full(300, np.inf)
    np.maximum.at(high, s[buy], p[buy])
    np.minimum.at(low, s[~buy], p[~buy])
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True]) if len(s) else []
    last[s[ends]] = p[ends]
    price = pd.Series(last).ffill().to_numpy()
    return price, high, low, len(s)


def load():
    if "--snapshot" in sys.argv:
        audit = pd.read_csv(OUT / "windows.csv")
        with np.load(OUT / "seconds.npz") as archive:
            return audit[audit.keep].reset_index(drop=True), {
                v: archive[v] for v in VENUES
            }
    tapes = {v: [] for v in VENUES}
    audit = []
    for day, rows in sample.groupby(sample.start_utc.str[:10]):
        coin = {v: pd.read_parquet(root / f"{v}_{day}.parquet") for v in VENUES[:2]}
        for start in rows.start_unix:
            frames = {"PM": pd.read_parquet(root / f"PM_{start}.parquet")}
            for v, d in coin.items():
                a, b = d.t.searchsorted([start, start + 300])
                frames[v] = d.iloc[a:b]
            sets = {v: seconds(d, start) for v, d in frames.items()}
            keep = all(np.isfinite(x[0][28]) for x in sets.values())
            audit.append([day, start, keep] + [sets[v][3] for v in VENUES])
            if keep:
                for v in VENUES:
                    tapes[v].append(sets[v][:3])
    audit = pd.DataFrame(audit, columns=["day", "start", "keep", *VENUES])
    audit.to_csv(OUT / "windows.csv", index=False)
    np.savez_compressed(OUT / "seconds.npz", **tapes)
    return audit[audit.keep].reset_index(drop=True), tapes


def limit_inventory(b, a, horizon, cap=3):
    # Each accepted unit exits at the mark boundary after horizon more bins.
    b, a = b.copy(), a.copy()
    q = np.zeros(len(b), int)
    for j in range(b.shape[1]):
        old = j - horizon - 1
        if old >= 0:
            q -= b[:, old].astype(int) - a[:, old]
        b[:, j] &= q < cap
        a[:, j] &= q > -cap
        q += b[:, j].astype(int) - a[:, j]
    return b, a


def simulate(tapes, meta, v, reference):
    price, high, low = np.array(tapes).transpose(1, 0, 2)
    train = (meta.day < SPLIT).to_numpy()
    # Each destination supplies one historical unit, frozen across all sources.
    changes = np.diff(price, axis=1)
    scale = np.sqrt(np.mean(changes[train, 29:] ** 2))
    other = np.array(reference)[:, 0]
    other_rms = np.sqrt(np.mean(np.diff(other, axis=1)[train, 29:] ** 2))
    grid = GRID[v]
    assert scale > 0
    vol = np.sqrt(pd.DataFrame(changes.T**2).rolling(30).mean().to_numpy().T)
    i = np.arange(60, 284)
    results = []
    for case, (delay, strict, horizon) in CASES.items():
        center = price[:, i - 1 - delay]
        sig = vol[:, i - 2 - delay]
        future = price[:, i + horizon]
        for kind, k in RULES:
            width = k * (sig if kind == "rolling" else scale)
            shift = 0.0
            if kind == "external":
                move = (other[:, i - 1 - delay] - other[:, i - 2 - delay]) / other_rms
                shift = 0.5 * scale * np.clip(move, -2, 2)
            bid = np.floor((center + shift - width) / grid + 1e-7) * grid
            ask = np.ceil((center + shift + width) / grid - 1e-7) * grid
            bid = np.minimum(bid, center - grid)
            ask = np.maximum(ask, center + grid)
            bid = np.floor(bid / grid + 1e-7) * grid
            ask = np.ceil(ask / grid - 1e-7) * grid
            active = (sig <= scale) if kind == "quiet" else np.ones_like(sig, bool)
            b = (
                active
                & (bid > 0)
                & (low[:, i] < bid - 1e-8 if strict else low[:, i] <= bid + 1e-8)
            )
            a = (
                active
                & (ask < 1 if v == "PM" else True)
                & (high[:, i] > ask + 1e-8 if strict else high[:, i] >= ask - 1e-8)
            )
            if kind == "capped":
                b, a = limit_inventory(b, a, horizon)
            edge = (b * (future - bid) + a * (ask - future)).sum(1)
            spread = (b * (center - bid) + a * (ask - center)).sum(1)
            x = meta[["day", "start"]].copy()
            x["venue"], x["case"], x["rule"] = v, case, f"{kind}-{k}"
            x["scale"], x["fills"], x["active"] = (
                scale,
                b.sum(1) + a.sum(1),
                active.sum(1),
            )
            x["score"], x["capture"] = edge / scale, spread / scale
            x["notional"] = (b * bid + a * ask).sum(1)
            results.append(x)
    return pd.concat(results, ignore_index=True)


def analyze(data):
    train = data[(data.day < SPLIT) & (data["case"] == "base")]
    fit = train.groupby(["venue", "rule"])[["fills", "score"]].mean().reset_index()
    fit.to_csv(OUT / "training.csv", index=False)
    eligible = fit[fit.fills >= 5]
    best = (
        eligible.loc[eligible.groupby("venue").score.idxmax()]
        .set_index("venue")
        .rule.to_dict()
    )
    print(best)
    test = data[data.day >= SPLIT]
    days = sorted(test.day.unique())
    assert len(days) == 7
    rng = np.random.default_rng(473)
    draws = rng.integers(len(days), size=(20000, len(days)))

    def summarize(values):
        boot = values[draws].mean(axis=1)
        return [values.mean(), *np.quantile(boot, [0.025, 0.975])]

    rows = []
    for case in CASES:
        group = test[test["case"] == case]
        gaps = {}
        for dest in VENUES:
            tape = group[group.venue == dest]
            daily = tape.pivot_table(index="day", columns="rule", values="score").loc[
                days
            ]
            for src in VENUES:
                rule = best[src]
                val = daily[rule].to_numpy()
                gap = daily[best[dest]].to_numpy() - val
                gaps[src, dest] = gap
                r = tape[tape.rule == rule]
                rows.append(
                    [
                        case,
                        src,
                        dest,
                        rule,
                        *summarize(val),
                        *summarize(gap),
                        r.fills.mean(),
                        r.scale.iloc[0],
                        r.capture.mean(),
                        r.score.sum() / r.fills.sum(),
                        1e4 * (r.score * r.scale).sum() / r.notional.sum(),
                    ]
                )
        extra = (
            gaps["Spot", "PM"]
            + gaps["Perp", "PM"]
            - gaps["Spot", "Perp"]
            - gaps["Perp", "Spot"]
        ) / 2
        rows.append(
            [case, "contrast", "PM", "extra loss", *summarize(extra)] + [np.nan] * 8
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "case",
            "source",
            "target",
            "rule",
            "score",
            "lo",
            "hi",
            "loss",
            "loss_lo",
            "loss_hi",
            "fills",
            "scale",
            "capture",
            "per_fill",
            "break_even_bps",
        ],
    )
    table.to_csv(OUT / "matrix.csv", index=False)
    print(
        table[(table["case"] == "base") | (table.source == "contrast")]
        .round(3)
        .to_string(index=False)
    )
    test.groupby(["case", "venue", "rule", "day"])[["score", "fills"]].mean().to_csv(
        OUT / "daily.csv"
    )


if __name__ == "__main__":
    meta, tapes = load()
    data = pd.concat(
        [
            simulate(tapes[v], meta, v, tapes["Perp" if v == "Spot" else "Spot"])
            for v in VENUES
        ],
        ignore_index=True,
    )
    data.to_parquet(OUT / "scores.parquet", index=False)
    analyze(data)
