# Do Bitcoin market-making strategies travel?

COS 473 · David Lee, Shane Williams, Kidus Giday

[Four-page research report](btc5m/output/transfer/Strategy-transfer.pdf) · [Reproduction guide](btc5m/transfer/README.md) · [Results](btc5m/output/transfer/)

We select a quoting policy separately on Binance BTCUSDT spot, Binance USD-M BTCUSDT perpetual futures and Polymarket five-minute BTC Up shares. We then replay every selected policy on every destination over synchronized July 2026 windows. The primary outcome is a five-second gross markout score per window. It measures hypothetical execution quality under a common trade-based fill rule. It does not measure realized returns.

## Reproduce offline

Start at the repository root with Python 3.12. The compact one-second snapshot is included so no market data downloads or API keys are needed for the replay.

```powershell
cd btc5m
python -m pip install -r requirements.txt -r transfer/requirements.txt
python -B -m pytest -q transfer/test_transfer.py tests/test_core.py
python -B transfer/study.py --snapshot
python -B transfer/diagnostics.py --snapshot
python -B transfer/report.py
python -B transfer/verify.py
```

## Where to look

| Path | Contents |
| --- | --- |
| [btc5m/transfer](btc5m/transfer/) | Collection, replay, analysis, report generation and checks |
| [matrix.csv](btc5m/output/transfer/matrix.csv) | Source-by-destination results, day bootstrap intervals and robustness checks |
| [windows.csv](btc5m/output/transfer/windows.csv) | Sampling and matched data coverage |
| [floors.csv](btc5m/output/transfer/floors.csv) | Day-level changes when the required training activity varies |
| [btc5m/src](btc5m/src/) | Shared converter and original research code |

The original Polymarket forecasting study motivated this comparison. The full repository also contains its separate configurations and outputs. The submission archive includes only the transfer study and its supporting source, tests and data index.
