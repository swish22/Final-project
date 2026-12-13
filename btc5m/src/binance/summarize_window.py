"""Summarize Polymarket parquet (days 0-12) and Binance UM perp for the same window.

usage (from btc5m/):
    python src/binance/summarize_window.py --days 0-12 --plots /path/to/media
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DAY_S = 86400


def load_markets(parquet_dir: Path, day_lo: int, day_hi: int) -> pd.DataFrame:
    rows = []
    for p in sorted((parquet_dir / "markets").glob("*.parquet")):
        rows.append(pd.read_parquet(p))
    if not rows:
        return pd.DataFrame()
    m = pd.concat(rows, ignore_index=True)
    return m[(m["day_idx"] >= day_lo) & (m["day_idx"] <= day_hi)].copy()


def sample_spreads(parquet_dir: Path, slugs: list[str], max_markets: int = 40) -> pd.DataFrame:
    """Mid / spread stats from Up top-of-book for a sample of markets."""
    out = []
    for slug in slugs[:max_markets]:
        path = parquet_dir / "book" / f"{slug}.parquet"
        if not path.exists():
            continue
        b = pd.read_parquet(path)
        if b.empty or "up_bid1" not in b.columns:
            continue
        mid = (b["up_bid1"] + b["up_ask1"]) / 2
        spr = b["up_ask1"] - b["up_bid1"]
        valid = spr.notna() & (spr >= 0) & mid.notna()
        if not valid.any():
            continue
        out.append({
            "slug": slug,
            "n_book": int(valid.sum()),
            "mid_mean": float(mid[valid].mean()),
            "spread_mean": float(spr[valid].mean()),
            "spread_median": float(spr[valid].median()),
            "spread_p90": float(spr[valid].quantile(0.9)),
        })
    return pd.DataFrame(out)


def perp_daily(parquet_root: Path) -> pd.DataFrame:
    rows = []
    agg_dir = parquet_root / "aggTrades"
    k_dir = parquet_root / "klines_1m"
    for p in sorted(agg_dir.glob("*.parquet")):
        day = p.stem
        df = pd.read_parquet(p, columns=["quantity", "price", "signed_qty", "ts"])
        kpath = k_dir / f"{day}.parquet"
        n_bars = len(pd.read_parquet(kpath, columns=["ts"])) if kpath.exists() else 0
        rows.append({
            "calendar_day": day,
            "n_agg_trades": len(df),
            "volume_btc": float(df["quantity"].sum()),
            "notional_usd": float((df["quantity"] * df["price"]).sum()),
            "vwap": float((df["quantity"] * df["price"]).sum() / df["quantity"].sum()),
            "signed_vol": float(df["signed_qty"].sum()),
            "n_1m_bars": n_bars,
            "ts_min": float(df["ts"].min()),
            "ts_max": float(df["ts"].max()),
        })
    return pd.DataFrame(rows)


def trade_bounce_bps(parquet_root: Path, day: str, max_rows: int = 200_000) -> dict:
    """Rough effective half-spread proxy: |Δp| when trade direction flips, in bps of mid."""
    p = parquet_root / "aggTrades" / f"{day}.parquet"
    df = pd.read_parquet(p, columns=["price", "is_buyer_maker"])
    if len(df) > max_rows:
        df = df.iloc[:max_rows]
    side = np.where(df["is_buyer_maker"].to_numpy(), -1, 1)
    px = df["price"].to_numpy(dtype=float)
    flip = side[1:] != side[:-1]
    if not flip.any():
        return {"day": day, "n_flips": 0}
    dp = np.abs(px[1:][flip] - px[:-1][flip])
    mid = 0.5 * (px[1:][flip] + px[:-1][flip])
    bps = 1e4 * dp / mid
    return {
        "day": day,
        "n_flips": int(flip.sum()),
        "bounce_bps_median": float(np.median(bps)),
        "bounce_bps_mean": float(np.mean(bps)),
        "bounce_bps_p90": float(np.quantile(bps, 0.9)),
    }


def save_plots(markets: pd.DataFrame, perp: pd.DataFrame, spreads: pd.DataFrame,
               bounce: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1) markets per day
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = markets.groupby("day_idx").size()
    ax.bar(counts.index.astype(int), counts.values, color="#1f4e79", width=0.8)
    ax.set_xlabel("Polymarket day index")
    ax.set_ylabel("Markets")
    ax.set_title("Five-minute markets per day (days 0–12)")
    ax.set_xticks(list(counts.index.astype(int)))
    fig.tight_layout()
    p = out_dir / "markets-per-day-0-12.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(p)

    # 2) Polymarket spread distribution (sample)
    if len(spreads):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(spreads["spread_mean"], bins=20, color="#c47a2c", edgecolor="white")
        ax.set_xlabel("Mean Up-token spread (ask − bid)")
        ax.set_ylabel("Markets (sample)")
        ax.set_title("Polymarket Up-book mean spread (sample of converted markets)")
        fig.tight_layout()
        p = out_dir / "polymarket-spread-sample-0-12.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)

    # 3) perp daily volume
    if len(perp):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(perp["calendar_day"], perp["volume_btc"], color="#2a6f4e")
        ax.set_xlabel("UTC calendar day")
        ax.set_ylabel("BTCUSDT perp volume (BTC)")
        ax.set_title("Binance USD-M BTCUSDT aggTrade volume by day")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        p = out_dir / "binance-perp-volume-by-day-0-12.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)

    # 4) bounce bps
    if len(bounce) and "bounce_bps_median" in bounce.columns:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(bounce["day"], bounce["bounce_bps_median"], marker="o", color="#1f4e79", label="median")
        ax.plot(bounce["day"], bounce["bounce_bps_p90"], marker="o", color="#c47a2c", label="p90")
        ax.set_xlabel("UTC calendar day")
        ax.set_ylabel("Trade-flip |Δp| (bps)")
        ax.set_title("Perp effective bounce (direction-flip) by day")
        ax.legend()
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        p = out_dir / "binance-perp-bounce-bps-0-12.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths.append(p)

    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default="0-12")
    ap.add_argument("--plots", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    lo, _, hi = args.days.partition("-")
    day_lo, day_hi = int(lo), int(hi or lo)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    parquet_dir = (ROOT / cfg["paths"]["parquet_dir"]).resolve()
    perp_dir = (ROOT / "data" / "binance_um_perp" / "parquet").resolve()

    markets = load_markets(parquet_dir, day_lo, day_hi)
    print(f"markets loaded: {len(markets)}", flush=True)
    spreads = sample_spreads(parquet_dir, markets["slug"].tolist(), max_markets=48) if len(markets) else pd.DataFrame()
    perp = perp_daily(perp_dir) if perp_dir.exists() else pd.DataFrame()
    bounce_rows = [trade_bounce_bps(perp_dir, d) for d in perp["calendar_day"].tolist()] if len(perp) else []
    bounce = pd.DataFrame(bounce_rows)

    paths = save_plots(markets, perp, spreads, bounce, args.plots)
    summary = {
        "day_lo": day_lo,
        "day_hi": day_hi,
        "n_markets": int(len(markets)),
        "markets_per_day": markets.groupby("day_idx").size().astype(int).to_dict() if len(markets) else {},
        "date_range_utc": {
            "first_start": datetime.fromtimestamp(int(markets["start_unix"].min()), tz=timezone.utc).isoformat()
            if len(markets) else None,
            "last_end": datetime.fromtimestamp(int(markets["end_unix"].max()), tz=timezone.utc).isoformat()
            if len(markets) else None,
        },
        "polymarket_spread_sample": spreads.describe().to_dict() if len(spreads) else {},
        "perp_daily": perp.to_dict(orient="records"),
        "perp_bounce": bounce.to_dict(orient="records"),
        "plot_paths": [str(p) for p in paths],
        "winner_counts": markets["winner"].value_counts().to_dict() if len(markets) and "winner" in markets else {},
        "mean_trades_window": float(markets["n_trades_window"].mean()) if len(markets) else None,
        "median_trades_window": float(markets["n_trades_window"].median()) if len(markets) else None,
    }
    out = args.json_out or (args.plots.parent / "internal" / "days-0-12-summary.json")
    # default json next to plots if under media; else cwd
    if args.json_out:
        out = args.json_out
    else:
        out = ROOT / "data" / "binance_um_perp" / "window_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({"plots": [str(p) for p in paths], "json": str(out)}, indent=2))


if __name__ == "__main__":
    main()
