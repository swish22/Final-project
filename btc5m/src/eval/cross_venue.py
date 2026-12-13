"""Load venue tapes and run continuous-venue MM for Polymarket day windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from grid import Spot, build_spot, ewma_sigma, load_markets
from mm.continuous_replay import (
    SUMMARY_COLS as COIN_SUMMARY_COLS,
    CoinSpec,
    bucket_coin_trades,
    make_quoter,
    prepare_arrays,
    replay_coin,
)

DAY_S = 86400


def day_windows(markets: pd.DataFrame, day_lo: int, day_hi: int) -> pd.DataFrame:
    """Polymarket day_idx -> [start_unix, end_unix] covering all markets that day."""
    first = int(markets["start_unix"].min())
    m = markets.copy()
    m["day_idx"] = ((m["start_unix"] - first) // DAY_S).astype(int)
    m = m.loc[m["day_idx"].between(day_lo, day_hi)]
    if m.empty:
        raise ValueError(f"no markets for days {day_lo}-{day_hi}")
    return (
        m.groupby("day_idx", as_index=False)
        .agg(start_unix=("start_unix", "min"), end_unix=("end_unix", "max"), n_markets=("slug", "count"))
        .sort_values("day_idx")
    )


def slice_spot(spot: Spot, start: int, end: int, proxy: str = "binance") -> pd.DataFrame:
    frame = spot.frame
    mask = (frame["sec"] >= start) & (frame["sec"] <= end)
    f = frame.loc[mask].copy()
    if f.empty:
        return f
    price = spot.price(proxy)
    sig = spot.sigma(proxy, 1200.0)
    idx = f.index.to_numpy()
    f["mid"] = price[idx]
    f["sigma"] = sig[idx]
    if "binance_last" in f.columns:
        f["last"] = f["binance_last"].where(f["binance_last"].notna(), f["mid"])
    else:
        f["last"] = f["mid"]
    return f


def spot_flow_from_1s(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One synthetic print per second with nonzero signed volume at the last price."""
    vol = f["binance_signed_vol"].to_numpy(dtype=float)
    last = f.get("binance_last", f["mid"]).to_numpy(dtype=float)
    sec = f["sec"].to_numpy(dtype=np.int64)
    hits = np.abs(vol) > 1e-12
    ts = sec.astype(float) + 0.5
    is_sell = (vol < 0) & hits
    size = np.abs(vol) * hits
    price = np.where(np.isfinite(last) & (last > 0), last, f["mid"].to_numpy(dtype=float))
    return ts[hits], is_sell[hits], price[hits], size[hits]


def load_perp_window(perp_dir: Path, start: int, end: int) -> pd.DataFrame:
    root = Path(perp_dir) / "parquet" / "aggTrades"
    if not root.exists():
        raise FileNotFoundError(root)
    frames = []
    lo_day = pd.to_datetime(start, unit="s", utc=True).date()
    hi_day = pd.to_datetime(end, unit="s", utc=True).date()
    days = pd.date_range(lo_day, hi_day, freq="D")
    for d in days:
        path = root / f"{d:%Y-%m-%d}.parquet"
        if not path.exists():
            continue
        g = pd.read_parquet(path, columns=["ts", "price", "quantity", "is_buyer_maker"])
        g = g.loc[(g["ts"] >= start) & (g["ts"] <= end)]
        if len(g):
            frames.append(g)
    if not frames:
        return pd.DataFrame(columns=["ts", "price", "quantity", "is_buyer_maker"])
    return pd.concat(frames, ignore_index=True)


def perp_second_mid(trades: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    if trades.empty:
        sec = np.arange(start, end + 1, dtype=np.int64)
        return pd.DataFrame({"sec": sec, "mid": np.nan, "sigma": np.nan})
    sec = np.arange(start, end + 1, dtype=np.int64)
    tsec = np.ceil(trades["ts"].to_numpy() - 1e-9).astype(np.int64)
    last = trades.groupby(tsec)["price"].last()
    mid = last.reindex(sec).ffill().bfill()
    sigma = pd.Series(ewma_sigma(mid.to_numpy(dtype=float), 1200.0), index=sec)
    return pd.DataFrame({"sec": sec, "mid": mid.to_numpy(), "sigma": sigma.to_numpy()})


def perp_trades(trades: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    is_sell = trades["is_buyer_maker"].to_numpy(dtype=bool)
    return (
        trades["ts"].to_numpy(dtype=float),
        is_sell,
        trades["price"].to_numpy(dtype=float),
        trades["quantity"].to_numpy(dtype=float),
    )


def align_fair(local: pd.DataFrame, other: pd.DataFrame, lag_s: int) -> np.ndarray:
    """Fair from `other` mid aligned to local seconds with optional positive lag."""
    merged = local[["sec"]].merge(other[["sec", "mid"]].rename(columns={"mid": "fair"}), on="sec", how="left")
    fair = merged["fair"].ffill().bfill().to_numpy(dtype=float)
    if lag_s > 0:
        fair = np.concatenate([np.full(lag_s, np.nan), fair[:-lag_s]])
        fair = pd.Series(fair).ffill().bfill().to_numpy(dtype=float)
    return np.where(np.isfinite(fair), fair, local["mid"].to_numpy(dtype=float))


def run_coin_window(
    venue: str,
    spec: CoinSpec,
    local: pd.DataFrame,
    trades_ts,
    trades_sell,
    trades_px,
    trades_sz,
    fair_mid: np.ndarray,
) -> dict:
    local = local.dropna(subset=["mid"])
    if len(local) < 2:
        return {c: 0.0 if c != "seconds" else 0 for c in COIN_SUMMARY_COLS} | {"venue": venue, "day_idx": np.nan}
    sec = local["sec"].to_numpy()
    mid = local["mid"].to_numpy(dtype=float)
    sigma = local["sigma"].to_numpy(dtype=float)
    a = prepare_arrays(sec, mid, fair_mid, sigma, spec.delta_s, spec.bbo_half_usd)
    if a is None:
        return {c: 0.0 if c != "seconds" else 0 for c in COIN_SUMMARY_COLS}
    trades = bucket_coin_trades(trades_ts, trades_sell, trades_px, trades_sz, a["t0"], a["n"])
    summary, _ = replay_coin(
        a, trades, make_quoter(spec), spec.maker_fee_bps, min_edge_usd=spec.min_edge_usd
    )
    summary["venue"] = venue
    return summary


def run_spot_day(spot: Spot, window, spec: CoinSpec, perp_mid: pd.DataFrame | None) -> dict:
    start, end = int(window["start_unix"]), int(window["end_unix"])
    f = slice_spot(spot, start, end)
    fair = f["mid"].to_numpy(dtype=float)
    if spec.fair == "cross_perp" and perp_mid is not None and len(perp_mid):
        fair = align_fair(f, perp_mid, spec.delta_s)
    ts, sell, px, sz = spot_flow_from_1s(f)
    out = run_coin_window("binance_spot", spec, f, ts, sell, px, sz, fair)
    out["day_idx"] = int(window["day_idx"])
    out["label"] = spec.label
    return out


def run_perp_day(perp_dir: Path, spot_mid: pd.DataFrame | None, window, spec: CoinSpec,
                 raw: pd.DataFrame | None = None, perp_mid: pd.DataFrame | None = None) -> dict:
    start, end = int(window["start_unix"]), int(window["end_unix"])
    if raw is None:
        raw = load_perp_window(perp_dir, start, end)
    f = perp_mid if perp_mid is not None else perp_second_mid(raw, start, end)
    fair = f["mid"].to_numpy(dtype=float)
    if spec.fair == "cross_spot" and spot_mid is not None and len(spot_mid):
        fair = align_fair(f, spot_mid, spec.delta_s)
    ts, sell, px, sz = perp_trades(raw)
    out = run_coin_window("binance_perp", spec, f, ts, sell, px, sz, fair)
    out["day_idx"] = int(window["day_idx"])
    out["label"] = spec.label
    return out


def summarize_coin_rows(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    agg = df.groupby(["venue", "label"], sort=False).agg(
        days=("day_idx", "nunique"),
        seconds=("seconds", "sum"),
        fills=("n_fills", "sum"),
        stale_hits=("n_stale", "sum"),
        btc_volume=("btc_volume", "sum"),
        pnl=("pnl", "sum"),
        spread_capture=("spread_capture", "sum"),
        markout_1s=("markout_1s", "sum"),
        markout_30s=("markout_30s", "sum"),
        fees=("fees", "sum"),
        quote_any_s=("quote_any_s", "sum"),
        quote_both_s=("quote_both_s", "sum"),
        mean_abs_inv=("mean_abs_inv", "mean"),
        max_abs_inv=("max_abs_inv", "max"),
        spread_sum=("spread_sum", "sum"),
        notional_usd=("notional_usd", "sum"),
    ).reset_index()
    notion = agg["notional_usd"].replace(0, np.nan)
    agg["spread_capture_bps"] = agg["spread_capture"] / notion * 1e4
    agg["markout_1s_bps"] = agg["markout_1s"] / notion * 1e4
    agg["markout_30s_bps"] = agg["markout_30s"] / notion * 1e4
    both = agg["quote_both_s"].replace(0, np.nan)
    agg["quoted_spread_usd"] = agg["spread_sum"] / both
    agg["uptime"] = agg["quote_any_s"] / agg["seconds"]
    agg["stale_rate"] = agg["stale_hits"] / agg["fills"].replace(0, np.nan)
    return agg


def prepare_context(parquet_dir: Path, day_lo: int, day_hi: int):
    markets = load_markets(parquet_dir)
    windows = day_windows(markets, day_lo, day_hi)
    clock_ok = markets["offset_iqr_ms"] <= 50
    spot = build_spot(parquet_dir, markets.loc[clock_ok])
    return markets, windows, spot