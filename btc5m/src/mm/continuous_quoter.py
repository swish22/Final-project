"""Inventory-skewed quoter for BTC price markets (spot / perp).

Internal prices are integer mills (USD * 1000). `h_min` and `gamma` are in USD and
BTC respectively, same units as the Polymarket quoter's economic meaning.
"""
from __future__ import annotations

import math

NONE = -1
REFRESH_S = 1.0


class CoinQuoter:
    def __init__(
        self,
        h_min: float,
        kappa: float,
        gamma: float,
        size: float,
        inv_cap: float,
        delta_s: float,
        tick: float = 0.10,
        bbo_buffer: float = 0.0,
    ):
        self.h_min_m = float(h_min) * 1000.0
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        self.size = float(size)
        self.inv_cap = float(inv_cap)
        self.delta_s = float(delta_s)
        self.tick_m = int(round(float(tick) * 1000.0))
        self.bbo_buffer_m = int(round(float(bbo_buffer) * 1000.0))
        self.sqrt_horizon = math.sqrt(max(self.delta_s, 0.0) + REFRESH_S)

    def quote_mills(self, fair_m, sigma, inventory, seen_bid_m, seen_ask_m):
        """fair_m and seen_* are integer mills (USD * 1000). Returns mills + BTC sizes."""
        if fair_m != fair_m or fair_m <= 0:
            return NONE, NONE, 0.0, 0.0
        half = self.h_min_m
        fair_usd = fair_m / 1000.0
        if self.kappa > 0.0 and sigma == sigma and sigma > 0:
            wide = self.kappa * fair_usd * sigma * self.sqrt_horizon * 1000.0
            if wide == wide and wide > half:
                half = wide
        center = fair_m - self.gamma * inventory * 1000.0
        bid = _to_tick_m(center - half, self.tick_m, down=True)
        ask = _to_tick_m(center + half, self.tick_m, down=False)
        if seen_ask_m != NONE:
            bid = min(bid, _to_tick_m(seen_ask_m - self.bbo_buffer_m - self.tick_m, self.tick_m, down=True))
        if seen_bid_m != NONE:
            ask = max(ask, _to_tick_m(seen_bid_m + self.bbo_buffer_m + self.tick_m, self.tick_m, down=False))
        if bid != NONE and ask != NONE and bid >= ask:
            return NONE, NONE, 0.0, 0.0
        bid_size = min(self.size, self.inv_cap - inventory) if bid != NONE else 0.0
        ask_size = min(self.size, self.inv_cap + inventory) if ask != NONE else 0.0
        if bid_size <= 1e-9:
            bid, bid_size = NONE, 0.0
        if ask_size <= 1e-9:
            ask, ask_size = NONE, 0.0
        return bid, ask, float(bid_size), float(ask_size)


def _to_tick_m(price_m, tick_m: int, down: bool):
    if price_m != price_m or price_m <= 0 or tick_m <= 0:
        return NONE
    units = price_m / tick_m
    if down:
        return int(math.floor(units + 1e-9)) * tick_m
    return int(math.ceil(units - 1e-9)) * tick_m