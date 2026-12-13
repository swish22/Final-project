"""Cross-venue market-making comparison (Polymarket vs Binance spot vs UM perp).

Usage (from btc5m/):
    python run_cross_venue.py pilot
    python run_cross_venue.py run --config config_cross_venue.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

from eval.cross_venue import (  # noqa: E402
    CoinSpec,
    day_windows,
    load_markets,
    perp_second_mid,
    prepare_context,
    run_perp_day,
    run_spot_day,
    slice_spot,
    summarize_coin_rows,
)
from eval.mm_metrics import summarize as summarize_pm  # noqa: E402
from grid import attach_spot, build_pm_grid, basis_table, market_spot_table  # noqa: E402
from mm.replay import make_quoter, run_specs  # noqa: E402
from models.base import MarketMid  # noqa: E402
from validate.checks import validate  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cfg(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def coin_specs(cfg: dict, technique: dict) -> list[CoinSpec]:
    c = cfg["coin"]
    out = []
    for h_min, kappa, gamma in product(
        c["h_min_grid_usd"], c["kappa_grid"], c["gamma_grid"]
    ):
        label = f"{technique['name']}|{technique['fair']}|h{h_min}|k{kappa}|g{gamma}"
        out.append(
            CoinSpec(
                label=label,
                fair=technique["fair"],
                delta_s=int(c["delta_s"]),
                h_min=float(h_min),
                kappa=float(kappa),
                gamma=float(gamma),
                size=float(c["size"]),
                inv_cap=float(c["inv_cap"]),
                tick=float(c["tick"]),
                bbo_half_usd=float(c["bbo_half_usd"]),
                maker_fee_bps=float(c["maker_fee_bps"]),
            )
        )
    return out


def pm_specs(cfg: dict, technique_name: str) -> list[dict]:
    p = cfg["polymarket"]
    specs = []
    for h_min in p["h_min_grid"]:
        specs.append({
            "label": f"pm|{technique_name}|h{h_min}",
            "model": p["model"],
            "fill_rule": "cautious",
            "delta_s": int(p["delta_s"]),
            "h_min": float(h_min),
            "kappa": float(p["kappa"]),
            "gamma": float(p["gamma"]),
            "tau_stop": float(p["tau_stop"]),
            "size": float(p["size"]),
            "inv_cap": float(p["inv_cap"]),
        })
    return specs


def run_technique(cfg: dict, technique: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    parquet_dir = (ROOT / cfg["paths"]["parquet_dir"]).resolve()
    perp_dir = (ROOT / cfg["paths"]["binance_um_perp_dir"]).resolve()
    out = (ROOT / cfg["paths"]["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = int(cfg["window"]["day_lo"]), int(cfg["window"]["day_hi"])
    log(f"technique={technique['name']} fair={technique.get('fair', 'n/a')} days {lo}-{hi}")

    markets, windows, spot = prepare_context(parquet_dir, lo, hi)
    specs = coin_specs(cfg, technique)
    coin_rows = []

    for _, window in windows.iterrows():
        spot_mid = slice_spot(spot, int(window["start_unix"]), int(window["end_unix"]))
        perp_mid = None
        if "binance_perp" in technique.get("venues", []) or technique.get("fair") == "cross_perp":
            from eval.cross_venue import load_perp_window

            raw = load_perp_window(perp_dir, int(window["start_unix"]), int(window["end_unix"]))
            perp_mid = perp_second_mid(raw, int(window["start_unix"]), int(window["end_unix"]))
        if "binance_spot" in technique.get("venues", []):
            for spec in specs:
                coin_rows.append(run_spot_day(spot, window, spec, perp_mid))
        if "binance_perp" in technique.get("venues", []):
            for spec in specs:
                coin_rows.append(run_perp_day(perp_dir, spot_mid, window, spec))

    coin_summary = summarize_coin_rows(coin_rows)

    # Polymarket replay on the same day indices
    pm_summary = pd.DataFrame()
    kept = markets.loc[
        ((markets["start_unix"] - markets["start_unix"].min()) // 86400).between(lo, hi)
    ]
    if len(kept):
        kept = kept.loc[kept["offset_iqr_ms"] <= 50].copy()
        spot_table = market_spot_table(markets, spot)
        pm_grid, pm_stats = build_pm_grid(parquet_dir, kept, int(cfg.get("workers", 6)), out / "cache")
        main_cfg = load_cfg(ROOT / "config.yaml")
        kept_v, _, _ = validate(kept, pm_stats, spot_table, main_cfg)
        if not kept_v.empty:
            basis, fit = basis_table(markets, spot_table, "binance"), {"beta": 1.0, "sd": 0.0}
            frame = attach_spot(pm_grid, kept_v, spot, basis, "binance", 1200.0, 1.0, 1.0, 0.0)
            frame["p_market"] = MarketMid(0.005, 0.995).predict(frame).to_numpy()
            frame["dp_market"] = 0.0
            pm_specs_list = pm_specs(cfg, technique["name"])
            summaries, _, _ = run_specs(
                frame.loc[frame["slug"].isin(kept_v["slug"])],
                pm_specs_list,
                parquet_dir,
                workers=int(cfg.get("workers", 6)),
            )
            meta = kept_v[["slug", "start_unix", "day_idx"]].copy()
            meta["day_idx"] = ((meta["start_unix"] - meta["start_unix"].min()) // 86400).astype(int)
            start_map = kept_v.set_index("slug")["start_unix"]
            summaries = summaries.merge(meta[["slug", "day_idx"]], on="slug", how="left")
            summaries["start_unix"] = summaries["slug"].map(start_map)
            summaries["venue"] = "polymarket_5m"
            summaries["label"] = summaries["label"].map(
                {s["label"]: s["label"] for s in pm_specs_list}
            )
            pm_metrics = summarize_pm(summaries)
            pm_metrics["venue"] = "polymarket_5m"
            pm_metrics["days"] = summaries["day_idx"].nunique()
            pm_summary = pm_metrics
            summaries.to_parquet(out / f"pm_summaries_{technique['name']}.parquet", index=False)

    if len(coin_summary):
        coin_summary.to_csv(out / f"coin_summary_{technique['name']}.csv", index=False)
    if len(pm_summary):
        pm_summary.to_csv(out / f"pm_summary_{technique['name']}.csv", index=False)
    return coin_summary, pm_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pilot", "run"])
    parser.add_argument("--config", default="config_cross_venue.yaml")
    args = parser.parse_args()
    cfg_path = ROOT / args.config
    cfg = load_cfg(cfg_path)
    if args.command == "pilot":
        cfg["window"] = {"day_lo": 0, "day_hi": 1}
    tables = []
    for tech in cfg["techniques"]:
        coin, pm = run_technique(cfg, tech)
        tables.append(("coin", tech["name"], coin))
        tables.append(("pm", tech["name"], pm))
    out = (ROOT / cfg["paths"]["output_dir"]).resolve()
    log(f"done — outputs in {out}")


if __name__ == "__main__":
    main()