# Strategy transfer across BTC markets

Run these commands in **Final-project/btc5m** with Python 3.12. The included research snapshot supports the whole replay offline. The original project and its frozen model settings are independent.

```powershell
python -m pip install -r requirements.txt -r transfer/requirements.txt
python -B -m pytest -q transfer/test_transfer.py tests/test_core.py
python -B transfer/study.py --snapshot
python -B transfer/diagnostics.py --snapshot
python -B transfer/report.py
```

To regenerate the one-second snapshot from public sources, run the following **instead of** the two snapshot commands. This downloads several GB, caches trade extracts under the ignored data/transfer directory, and skips completed files when resumed. A failed request is retried and a missing file stops analysis.

```powershell
python -B transfer/collect.py
python -B transfer/study.py
python -B transfer/diagnostics.py --snapshot
```

## Design

Use the bitcoin4 manifest in the parent repository, days July 11 through July 27, 2026 UTC, every odd hour at minute 20. July 27 ends before the last scheduled start. Use all three markets together or omit a window if any lacks a print in the first 29 seconds. Selection uses the first ten calendar days. The last seven days overlap prior project work and are a retrospective evaluation. The schedule reduces bandwidth and underrepresents activity at other minutes of the hour.

The underlying Binance data are [spot](https://data.binance.vision/?prefix=data/spot/daily/aggTrades/BTCUSDT/) and [USD-M perpetual](https://data.binance.vision/?prefix=data/futures/um/daily/aggTrades/BTCUSDT/) BTCUSDT daily aggTrades. See [Binance's schema](https://github.com/binance/binance-public-data). Spot timestamps are microseconds and perp timestamps milliseconds. Buyer-as-maker implies an aggressive sell. The project converter maps Polymarket Down trades to complementary Up trades, flips direction and flags apparent paired legs. Drop the flagged Down leg and unknown directions. Use exchange timestamps. Print counts are feed records, not unique traders or depth.

For second i, record the final print, maximum buyer-initiated price and minimum seller-initiated price in [i,i+1). Carry the last observed price forward only within the window. Empty extrema never fill. Decisions at seconds 60 through 283 use data through i-1. The one-second delay case uses i-2. Each order lives one second. A sell print at or below our bid fills one unit at the bid. A buy print at or above our ask fills one unit at the ask. Both can fill. Strict requires a trade beyond the price. There is no order-book reconstruction, queue, impact or volume allocation. A quote on the wrong side of the unobserved touch could execute differently or be rejected.

Each destination's unit is the root mean square of its one-second price changes ending at seconds 30 through 299 across training windows. The scale is fixed before evaluation. The signal source is also standardized using its own training history. Thus transfer requires historical scale calibration but no destination score optimization. Use half-width multipliers 0.5, 1, 1.5, 2 and 3. Round outwards on experimental grids of $0.01 spot, $0.10 perpetual and $0.01 Up, at least one grid step from the last trade. Suppress bids at or below zero and Up asks at or above one.

| Family | Rule |
| --- | --- |
| fixed | Constant multiple of the training unit around the last trade |
| rolling | Width uses the last 30 completed one-second changes' RMS instead |
| quiet | Fixed quotes only when the rolling RMS is at most the training unit |
| capped | Fixed quotes, suppress the inventory-increasing side at three net open units until marks expire |
| external | Shift fixed center by half the latest standardized one-second reference move, clipped to one destination unit. Use perp for spot and spot for perp and Up. |

Each buy contributes (future price minus bid) divided by the training unit. Each sell contributes (ask minus future price) divided by the same unit. Mark at the last available print as of the end of bin i+5, five seconds after the order expires. Sum over all 224 decisions including zeros. This is a gross markout score, not realized profit. Marks overlap. The capped rule removes units at the mark boundary. No liquidation, settlement, fees, rebates or funding are simulated. The optional break_even_bps column divides total gross marked value by fill notional and multiplies by 10,000. A negative value means a subsidy would be needed even before exit costs.

Choose the highest in-sample mean score subject to at least five fills per training window on average. Freeze both family and multiplier. All stress tests reuse these choices. For target t, loss from source s is the target's local score minus score of s on t. The primary contrast averages the two losses into Up, then subtracts the average of the two Binance-to-Binance losses. Compute daily means, then weight dates equally. Percentile intervals use 20,000 paired resamples of the seven UTC dates with replacement, seed 473. They condition on the selected rules. Daily dependence, training uncertainty and repeated exploratory analysis limit inference.

## Outputs in output/transfer

* Strategy-transfer.pdf is the four-page report.
* windows.csv audits the schedule, inclusion and print counts. seconds.npz holds venue arrays in retained window order, with axes window, field (last, high buy, low sell), second.
* scores.parquet contains the complete replay by window, scenario and rule. training.csv gives the tuning grid. daily.csv gives evaluation-day averages.
* matrix.csv includes scores, paired losses, and a contrast row per scenario. capture is the signed distance earned versus the decision price before subsequent movements. Fills and capture are pooled per window.
* families.csv reports training-selected representatives within each eligible family. ranks.csv and rank_correlation.csv compare all 25 evaluation rankings with average ranks for ties. floors.csv varies the training activity threshold. tapes.csv summarizes evaluation feeds.
* These windows cannot identify liquidity effects separately from payoff, tick, data aggregation or market design. No inference about the strategies actually used by firms is intended.
The secondary per_fill.csv reselects rules by total training score divided by total fills, with the same five-fill floor. It evaluates the same ratio on the pooled test set. This changes the estimand and does not equalize exposure or fill timing.


The exploratory agreement.csv compares Spearman rank correlations using pooled window means and pooled per-fill ratios. Resample seven dates jointly, retaining all windows on each sampled date and reranking the policies on every draw. The difference is spot–perpetual agreement minus the mean of both correlations involving Polymarket. activity.csv gives within-market rank correlations with fill counts.

Run `python -B transfer/verify.py` to audit the results. Run `python -B transfer/package_submission.py` to assemble the ZIP in the parent of the repository, replay it offline in a temporary folder and compare all CSV outputs. The PDF narrative is specific to the July sample. Review it before using a different sample.
