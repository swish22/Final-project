"""Replay a coin quoter on a one-second grid with an aggressor trade tape.

Stale-quote hits mirror the Polymarket replay: if the mid moves through our
resting price during (t, t + 1], we are filled in full at that price.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mm.continuous_quoter import NONE, CoinQuoter

MAKER_FEE_BPS = 0.2  # USD-M maker ≈ 0.02%; spot similar order of magnitude
SUMMARY_COLS = [
    "pnl", "notional_usd", "n_fills", "n_cross", "n_stale", "btc_volume", "spread_capture",
    "markout_1s", "markout_30s", "fees", "quote_any_s", "quote_both_s",
    "spread_sum", "rejects", "max_abs_inv", "mean_abs_inv", "min_equity", "seconds",
]


@dataclass(frozen=True)
class CoinSpec:
    label: str
    fair: str  # local_mid | cross_spot | cross_perp
    delta_s: int
    h_min: float
    kappa: float
    gamma: float
    size: float
    inv_cap: float
    tick: float
    bbo_half_usd: float
    maker_fee_bps: float = MAKER_FEE_BPS
    min_edge_usd: float = 0.0


def make_quoter(spec: CoinSpec) -> CoinQuoter:
    return CoinQuoter(
        h_min=spec.h_min,
        kappa=spec.kappa,
        gamma=spec.gamma,
        size=spec.size,
        inv_cap=spec.inv_cap,
        delta_s=spec.delta_s,
        tick=spec.tick,
        bbo_buffer=spec.bbo_half_usd,
    )


def _lag(values: np.ndarray, delta: int, fill=np.nan):
    n = len(values)
    if delta <= 0:
        return values.copy()
    out = np.full(n, fill, dtype=float)
    out[delta:] = values[:-delta]
    return out


def bucket_coin_trades(ts: np.ndarray, is_sell: np.ndarray, price: np.ndarray, size: np.ndarray, t0: int, n: int):
    """Aggressor prints -> bucket index i where trade occurs in (t0+i, t0+i+1]."""
    grouped = {}
    if len(ts) == 0:
        return grouped
    index = (np.ceil(ts - 1e-9).astype(np.int64) - 1) - t0
    for i, stamp, sell, px, sz in zip(index.tolist(), ts.tolist(), is_sell.tolist(),
                                      price.tolist(), size.tolist()):
        if 0 <= i < n and sz > 0 and px > 0:
            grouped.setdefault(i, []).append((stamp, sell, px, sz))
    return grouped


def prepare_arrays(sec, mid, fair, sigma, delta_s, bbo_half):
    """One second per row; mid is the venue reference, fair is where we center quotes."""
    sec = np.asarray(sec, dtype=np.int64)
    order = np.argsort(sec)
    sec, mid, fair, sigma = sec[order], mid[order], fair[order], sigma[order]
    n = max(0, len(sec) - 1)
    if n == 0:
        return None
    t0 = int(sec[0])
    d = int(delta_s)
    lag_mid = _lag(mid, d)
    lag_fair = _lag(fair, d)
    lag_sigma = _lag(sigma, d)
    ok = np.isfinite(lag_mid)
    seen_bid = np.where(ok, np.maximum(lag_mid - bbo_half, 1.0) * 1000, NONE)
    seen_ask = np.where(ok, (lag_mid + bbo_half) * 1000, NONE)
    m = (np.asarray(mid, dtype=float) * 1000).astype(np.int64)
    hi_next = m[1 : n + 1]
    lo_next = m[1 : n + 1]
    fair_m = lag_fair * 1000
    return {
        "n": n,
        "t0": t0,
        "fair_m": fair_m.tolist(),
        "local_m": (lag_mid * 1000).tolist(),
        "sigma": lag_sigma.tolist(),
        "seen_bid": np.round(seen_bid).astype(np.int64).tolist(),
        "seen_ask": np.round(seen_ask).astype(np.int64).tolist(),
        "hi_mid": hi_next.astype(np.int64).tolist(),
        "lo_mid": lo_next.astype(np.int64).tolist(),
        "mid": m.tolist(),
    }


def replay_coin(a, trades, quoter: CoinQuoter, maker_fee_bps: float, want_fills: bool = False,
                min_edge_usd: float = 0.0):
    n = a["n"]
    fair_m, sigma = a["fair_m"], a["sigma"]
    seen_bid, seen_ask = a["seen_bid"], a["seen_ask"]
    hi_mid, lo_mid, mid = a["hi_mid"], a["lo_mid"], a["mid"]
    local_m = a.get("local_m") or fair_m
    quote = quoter.quote_mills
    edge_m = float(min_edge_usd) * 1000.0

    cash = inventory = 0.0
    b_px, b_sz = NONE, 0.0
    a_px, a_sz = NONE, 0.0
    fills = []
    quote_any = quote_both = rejects = 0
    spread_sum = abs_inv_sum = max_abs_inv = 0.0
    min_equity = 0.0
    last_mid = mid[0] / 1000.0 if mid else 0.0

    for i in range(n):
        if edge_m > 0.0 and abs(fair_m[i] - local_m[i]) < edge_m:
            qb, qa, qbs, qas = NONE, NONE, 0.0, 0.0
        else:
            qb, qa, qbs, qas = quote(fair_m[i], sigma[i], inventory, seen_bid[i], seen_ask[i])
        if qb != NONE and qa != NONE and qb >= qa:
            qb = qa = NONE
            rejects += 1

        if qb == NONE:
            b_px, b_sz = NONE, 0.0
        elif qb == b_px and b_sz > 0:
            b_sz = min(b_sz, qbs)
        else:
            b_px, b_sz = qb, qbs
        if qa == NONE:
            a_px, a_sz = NONE, 0.0
        elif qa == a_px and a_sz > 0:
            a_sz = min(a_sz, qas)
        else:
            a_px, a_sz = qa, qas

        if b_px != NONE or a_px != NONE:
            quote_any += 1
            if b_px != NONE and a_px != NONE:
                quote_both += 1
                spread_sum += (a_px - b_px) / 1000.0

        here = trades.get(i)
        if here:
            for stamp, sell, price_m, size in here:
                px = int(round(price_m * 1000))
                if sell:
                    if b_px == NONE or b_sz <= 0 or px > b_px:
                        continue
                    fill = min(b_sz, size)
                    b_sz -= fill
                    cash -= (b_px / 1000.0) * fill
                    inventory += fill
                    fills.append((i, stamp, 1, b_px, fill, "trade", inventory))
                else:
                    if a_px == NONE or a_sz <= 0 or px < a_px:
                        continue
                    fill = min(a_sz, size)
                    a_sz -= fill
                    cash += (a_px / 1000.0) * fill
                    inventory -= fill
                    fills.append((i, stamp, -1, a_px, fill, "trade", inventory))

        stale = 0
        if b_px != NONE and b_sz > 1e-9 and lo_mid[i] <= b_px:
            cash -= (b_px / 1000.0) * b_sz
            inventory += b_sz
            fills.append((i, a["t0"] + i + 1.0, 1, b_px, b_sz, "stale", inventory))
            stale += 1
            b_sz = 0.0
        if a_px != NONE and a_sz > 1e-9 and hi_mid[i] >= a_px:
            cash += (a_px / 1000.0) * a_sz
            inventory -= a_sz
            fills.append((i, a["t0"] + i + 1.0, -1, a_px, a_sz, "stale", inventory))
            stale += 1
            a_sz = 0.0

        m = mid[i + 1] if i + 1 < len(mid) else mid[-1]
        if m > 0:
            last_mid = m / 1000.0
        equity = cash + inventory * last_mid
        min_equity = min(min_equity, equity)
        held = abs(inventory)
        abs_inv_sum += held
        max_abs_inv = max(max_abs_inv, held)

    def mark(j):
        if j < 0 or j >= len(mid):
            return last_mid
        v = mid[j] / 1000.0
        return v if v > 0 else last_mid

    shares = capture = mo1 = mo30 = fees = 0.0
    n_stale = n_cross = 0
    for i, stamp, side, price_m, size, kind, _ in fills:
        price = price_m / 1000.0
        before = mark(i)
        shares += size
        capture += side * (before - price) * size
        mo1 += side * (mark(i + 2) - price) * size
        mo30 += side * (mark(i + 31) - price) * size
        fees += abs(price * size) * maker_fee_bps * 1e-4
        if kind == "stale":
            n_stale += 1
        elif kind == "cross":
            n_cross += 1

    pnl = cash + inventory * last_mid - fees
    notional = shares * last_mid if shares > 0 else 0.0
    summary = {
        "pnl": pnl,
        "notional_usd": notional,
        "n_fills": len(fills),
        "n_cross": n_cross,
        "n_stale": n_stale,
        "btc_volume": shares,
        "spread_capture": capture,
        "markout_1s": mo1,
        "markout_30s": mo30,
        "fees": fees,
        "quote_any_s": quote_any,
        "quote_both_s": quote_both,
        "spread_sum": spread_sum,
        "rejects": rejects,
        "max_abs_inv": max_abs_inv,
        "mean_abs_inv": abs_inv_sum / n if n else 0.0,
        "min_equity": min_equity,
        "seconds": n,
    }
    return summary, fills