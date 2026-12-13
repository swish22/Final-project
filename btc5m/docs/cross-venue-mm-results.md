# Cross-venue MM comparison (days 0–12)

Three venues on the same Polymarket day clock (indices 0–12, **3,743** five-minute markets converted per [days-0-12-data-update.md](days-0-12-data-update.md)):

| Venue | Tape | Fair value (baseline) |
| --- | --- | --- |
| Polymarket 5m Up/Down | Existing `mm/replay.py` on parquet book + trades | Ticket mid (`market` model) |
| Binance spot | Stitched capture `btc_1s` mids + per-second signed volume as aggressor flow | Local Binance mid |
| Binance USD-M BTCUSDT perp | Vision `aggTrades` daily parquet | Last trade mid per second |

Entry point: `btc5m/run_cross_venue.py` (`pilot` = days 0–1; `run` = config window). Continuous engine: `src/mm/continuous_quoter.py`, `src/mm/continuous_replay.py`, `src/eval/cross_venue.py`.

## Metrics alignment

| Metric | Polymarket | Spot / perp |
| --- | --- | --- |
| Spread / fee edge | `spread_capture_c` (¢ per share) | `spread_capture_bps` (on traded notional) |
| Short markout | `markout_5s_c` | `markout_1s_bps` |
| 30s markout | `markout_30s_c` | `markout_30s_bps` |
| Stale / slow quote | `n_cross` / fills (`cross_fill_share`) | `stale_rate` = stale hits / fills |
| Inventory | `mean_abs_inv` (shares) | `mean_abs_inv` (BTC) |

PM settlement PnL stays in the original replay; coin venues mark to mid at window end with maker fees (`maker_fee_bps` in config).

## Pilot (days 0–1): `local_mid` baseline

Technique **local_mid**: quote around the venue’s own mid; half-spread grid **$5 / $10 / $20** (plus κ, γ grid); post-only vs synthetic touch (±`bbo_half_usd`); **Δ = 0** s.

Representative row ( **$10** half-spread, κ = γ = 0):

| Venue | Fills | Stale / cross | Spread edge | Markout 1s | Markout 30s | PnL (window) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polymarket (`h=0.01`, market mid) | 64,752 | 17.6% cross | +1.45 ¢/sh | −1.48 ¢/sh (5s) | −1.42 ¢/sh | −$6,413 |
| Binance spot (`h=$10`) | 1,085 | 99.8% stale | +1.00 bps | −0.66 bps | −0.79 bps | −$178 |
| Binance perp (`h=$10`) | 4,310 | 1.0% stale | +1.00 bps | −0.51 bps | −0.56 bps | −$162 |

Artifacts: `btc5m/output/cross_venue/coin_summary_local_mid.csv`, `pm_summary_local_mid.csv`.

### Pilot readout

1. **Polymarket** still shows positive spread capture in ¢/share with **negative** 5s/30s markouts and large **cross** share — the same toxicity pattern as the held-out test in `run_all.py`, now on early days.
2. **Perp** with full aggTrades gives realistic fill mix (~1% stale) and sub-1 bps 30s markouts on traded notional at $10 wide quoting.
3. **Spot** from 1s aggregates is a **rough** tape: ~99% of fills are stale-quote hits because the simulator quotes every second while mids move; use perp + PM as the primary continuous-vs-binary contrast until spot flow is upgraded (trade-level captures or selective quoting — see sweep list below).

## Full window (days 0–12)

Config: `config_cross_venue_full.yaml` — **`local_mid`**, **$10** half-spread, κ = γ = 0, PM `market` mid with `h ∈ {0.01, 0.02}`.

| Venue | Fills | Stale / cross | Spread edge | Markout 1s | Markout 30s | PnL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polymarket (`h=0.01`, 3,712 markets) | 439,876 | 16.0% cross | +1.45 ¢/sh | −1.84 ¢/sh (5s) | −1.71 ¢/sh | −$54,205 |
| Binance spot (`h=$10`) | 29,568 | 47.1% stale | +1.55 bps | −0.08 bps | −0.16 bps | −$2,994 |
| Binance perp (`h=$10`) | 71,807 | 0.9% stale | +1.55 bps | −0.72 bps | −0.78 bps | −$3,972 |

CSV: `btc5m/output/cross_venue_full/coin_summary_local_mid.csv`, `pm_summary_local_mid.csv`.

## Technique queue

| Phase | Technique | Hypothesis |
| --- | --- | --- |
| Done | `local_mid` | Own-mid fair with spread grid; perp markouts stay O(1 bps) vs PM ticket toxicity. |
| Done | `cross_perp→spot` / `cross_spot→perp` | Other-venue mid as fair; markouts shrink if that venue leads. |
| Done | `lag_sweep` | A 1s quote lag kills coin spread capture and does not rescue PM. |
| Done | `selective_quote` | Quote only when \|perp−spot\| ≥ `h_min`; cuts empty-edge seconds. |
| Done | `inventory_skew` | γ in USD/BTC reduces mean \|inventory\| on perp without wiping spread bps. |

All variants: `btc5m/config_cross_venue_queue.yaml` (pilot) and `config_cross_venue_full.yaml` (days 0–12). Coin-only techniques skip the PM replay (`skip_pm`).

## Cross-venue fair (days 0–12)

Quote on one book, center on the **other** venue’s mid. Half-spread **$10**, κ = γ = 0, Δ = 0.

| Quote venue | Fair | Fills | Stale | Spread bps | Markout 1s | Markout 30s | PnL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spot (`local_mid`) | own mid | 29,568 | 47.1% | +1.55 | −0.08 | −0.16 | −$2,994 |
| Spot (`cross_perp`) | perp mid | 19,108 | 29.5% | **+2.77** | **+2.24** | **+2.24** | **+$211** |
| Perp (`local_mid`) | own mid | 71,807 | 0.9% | +1.55 | −0.72 | −0.78 | −$3,972 |
| Perp (`cross_spot`) | spot mid | 2,592 | 0.9% | +2.08 | −0.57 | −0.80 | −$136 |

Pilot (days 0–1) did **not** show the spot win (tiny fill count, negative markouts). The 13-day window is the one to trust: **perp→spot** is the only coin setting with **positive** short markouts, consistent with perp leading spot by enough to pick a better center. The reverse (spot→perp) thins fills and does not improve 30s markout vs local-mid perp.

Quoted two-sided spread on the cross-fair rows is ~$37 vs ~$20 local — the quotes sit off the local mid by the basis, so this is not an apples-to-apples “same book, smarter mid” only; some of the +2.2 bps is basis mean-reversion after a fill.

CSV: `btc5m/output/cross_venue_full/coin_summary_cross_perp_to_spot.csv`, `coin_summary_cross_spot_to_perp.csv`.

## Lag sweep (days 0–12)

Decision lag Δ on **local_mid** $10 quotes; PM `market` mid, `h=0.01`.

| Venue | Δ | Fills | Spread edge | Markout 30s | PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Perp | 0 | 71,807 | +1.55 bps | −0.78 bps | −$3,972 |
| Perp | 1 | 130,876 | **+0.38 bps** | −0.88 bps | −$9,360 |
| Spot | 0 | 29,568 | +1.55 bps | −0.16 bps | −$2,994 |
| Spot | 1 | 51,375 | +0.61 bps | −0.55 bps | −$7,008 |
| Polymarket | 0 | 439,876 | +1.45 ¢/sh | −1.71 ¢/sh | −$54,205 |
| Polymarket | 1 | 323,359 | +1.31 ¢/sh | −1.83 ¢/sh | −$42,582 (−$11.47 / mkt vs −$14.60) |

**Coin:** one second of stale fair **collapses spread capture** (~1.55 → 0.38 bps on perp) and **increases** stale hits; PnL worsens because more toxic flow hits the lagging quote. Pilot Δ=2 turned coin spread capture **negative**.

**PM:** lag reduces activity (and total loss) but 5s/30s markouts stay ~−1.8 ¢/sh — delay does not make the binary ticket a good MM job.

CSV: `coin_summary_lag_sweep.csv`, `pm_summary_lag_sweep.csv`.

## Selective quoting (days 0–12)

Quote only when \|other mid − local mid\| ≥ `h_min` ($10), with the other mid as fair (same as cross-fair plus a gate).

| Venue | Fills | Stale | Spread bps | Markout 30s | PnL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spot | 19,072 | 29.4% | +2.77 | +2.25 | +$216 |
| Perp | 2,474 | 1.0% | +2.10 | −0.83 | −$128 |

On this window the basis is **usually already > $10**, so the gate barely changes the cross-fair rows (spot stale 29.5% → 29.4%). Not a separate finalist; treat as a robustness check on `cross_perp→spot`.

## Inventory skew (perp, days 0–12)

γ is **USD per BTC** of inventory (center shift = γ × inventory). Local mid, $10 half-spread.

| γ | Fills | mean \|inv\| | Spread bps | Markout 30s | PnL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 71,807 | 0.0575 | 1.55 | −0.78 | −$3,972 |
| 50 | 81,619 | **0.0170** | 1.52 | −0.77 | −$4,644 |
| 100 | 85,902 | **0.0110** | 1.47 | −0.78 | −$4,856 |

Skew **works**: mean inventory drops ~3× at γ=50 with almost the same 30s markout. Total PnL is worse because more two-sided volume pays the 2 bp maker fee; per-notional spread capture only slips 0.03 bps.

Pilot γ ∈ {0.0001, 0.01} was a no-op (shift ≪ $0.01); the USD/BTC grid is the one reported.

## Finalists (for the comparison table)

1. **Polymarket** local mid, `h=0.01`, Δ=0 — wide tick, toxic markouts, ~16% cross.
2. **Perp local_mid** $10, Δ=0 — tight tape, ~1.55 bps capture, ~0.8 bps 30s toxicity, <1% stale.
3. **Spot + perp fair** (`cross_perp→spot`) — only coin row with **positive** 1s/30s markout on days 0–12.
4. **Perp + γ=50** — same markout as (2), much flatter inventory.

Lagged coin quotes (Δ=1) are a **negative control**, not a finalist.

## Limits (explicit)

- No BBO on perp Vision; mids from trades; spot book is synthetic around captured mids.
- Coin replay uses **1 s** refresh like PM; queue priority is simplified (no L2 queue depth on perp).
- Windows follow **Polymarket day** bounds (min/max market `start_unix`/`end_unix` per `day_idx`), not UTC calendar alone.