"""Download Binance USD-M perpetual BTCUSDT history from data.binance.vision.

Free public daily archives (no API key). bookTicker is not published for mid-2026
on Vision; this script pulls the series that are available for the Polymarket window.

usage (from btc5m/):
    python src/binance/download_um_perp.py --start 2026-07-10 --end 2026-07-23
    python src/binance/download_um_perp.py --align-polymarket-days 0-12

Writes under data/binance_um_perp/:
    raw/<series>/          original daily .zip
    parquet/<series>/      one Parquet file per calendar day (zstd)
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    )
}
BASE = "https://data.binance.vision"
SYMBOL = "BTCUSDT"
DAY_S = 86400

# series_name -> (url path template with {day}, dtypes / parse hints)
SERIES = {
    "aggTrades": {
        "path": f"data/futures/um/daily/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{{day}}.zip",
        "parse": "aggTrades",
    },
    "klines_1m": {
        "path": f"data/futures/um/daily/klines/{SYMBOL}/1m/{SYMBOL}-1m-{{day}}.zip",
        "parse": "klines",
    },
    "markPrice_1m": {
        "path": f"data/futures/um/daily/markPriceKlines/{SYMBOL}/1m/{SYMBOL}-1m-{{day}}.zip",
        "parse": "klines",
    },
    "metrics": {
        "path": f"data/futures/um/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{{day}}.zip",
        "parse": "metrics",
    },
    "bookDepth": {
        "path": f"data/futures/um/daily/bookDepth/{SYMBOL}/{SYMBOL}-bookDepth-{{day}}.zip",
        "parse": "bookDepth",
    },
}


def fetch(url: str, tries: int = 4) -> bytes:
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            if attempt == tries:
                raise
            time.sleep(3 * attempt)
        except Exception:
            if attempt == tries:
                raise
            time.sleep(3 * attempt)


def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def polymarket_calendar_span(index_path: Path, day_lo: int, day_hi: int) -> tuple[date, date]:
    """Map Polymarket day indices to inclusive UTC calendar dates covering the window."""
    rows = list(csv.DictReader(open(index_path)))
    first_start = int(rows[0]["start_unix"])
    chosen = [
        r for r in rows
        if day_lo <= (int(r["start_unix"]) - first_start) // DAY_S <= day_hi
    ]
    if not chosen:
        raise SystemExit(f"no markets for days {day_lo}-{day_hi} in {index_path}")
    t0 = int(chosen[0]["start_unix"])
    t1 = int(chosen[-1]["end_unix"])
    start = datetime.fromtimestamp(t0, tz=timezone.utc).date()
    end = datetime.fromtimestamp(t1 - 1, tz=timezone.utc).date()
    return start, end


def unzip_csv_bytes(blob: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:
            raise ValueError("zip has no csv")
        return zf.read(names[0])


def parse_csv(series: str, raw_csv: bytes) -> pd.DataFrame:
    kind = SERIES[series]["parse"]
    buf = io.BytesIO(raw_csv)
    if kind == "aggTrades":
        df = pd.read_csv(
            buf,
            dtype={
                "agg_trade_id": "int64",
                "price": "float64",
                "quantity": "float64",
                "first_trade_id": "int64",
                "last_trade_id": "int64",
                "transact_time": "int64",
                "is_buyer_maker": "bool",
            },
        )
        df["ts"] = df["transact_time"] / 1000.0
        df["signed_qty"] = df["quantity"].where(~df["is_buyer_maker"], -df["quantity"])
        return df
    if kind == "klines":
        df = pd.read_csv(buf)
        # Vision files include a header row.
        rename = {
            "open_time": "open_time_ms",
            "close_time": "close_time_ms",
            "count": "n_trades",
        }
        df = df.rename(columns=rename)
        for c in ("open", "high", "low", "close", "volume", "quote_volume",
                  "taker_buy_volume", "taker_buy_quote_volume"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df["open_time_ms"] = pd.to_numeric(df["open_time_ms"], errors="coerce").astype("int64")
        df["ts"] = df["open_time_ms"] / 1000.0
        keep = [c for c in (
            "ts", "open_time_ms", "open", "high", "low", "close", "volume",
            "close_time_ms", "quote_volume", "n_trades", "taker_buy_volume",
            "taker_buy_quote_volume",
        ) if c in df.columns]
        return df[keep]
    if kind == "metrics":
        df = pd.read_csv(buf)
        df["ts"] = pd.to_datetime(df["create_time"], utc=True).astype("int64") / 1e9
        for c in df.columns:
            if c not in ("create_time", "symbol", "ts"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df
    if kind == "bookDepth":
        df = pd.read_csv(buf)
        df["ts"] = pd.to_datetime(df["timestamp"], utc=True).astype("int64") / 1e9
        df["percentage"] = pd.to_numeric(df["percentage"], errors="coerce")
        df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
        df["notional"] = pd.to_numeric(df["notional"], errors="coerce")
        return df[["ts", "timestamp", "percentage", "depth", "notional"]]
    raise ValueError(series)


def convert_day(series: str, day: date, raw_dir: Path, parquet_dir: Path, force: bool) -> str:
    day_s = day.isoformat()
    zip_path = raw_dir / series / f"{day_s}.zip"
    pq_path = parquet_dir / series / f"{day_s}.parquet"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    pq_path.parent.mkdir(parents=True, exist_ok=True)

    if pq_path.exists() and not force:
        return f"{series} {day_s}: skip (parquet exists)"

    url = f"{BASE}/{SERIES[series]['path'].format(day=day_s)}"
    if not zip_path.exists() or force:
        try:
            blob = fetch(url)
        except urllib.error.HTTPError as e:
            return f"{series} {day_s}: FAILED HTTP {e.code}"
        zip_path.write_bytes(blob)
    else:
        blob = zip_path.read_bytes()

    df = parse_csv(series, unzip_csv_bytes(blob))
    df["calendar_day"] = day_s
    df["symbol"] = SYMBOL
    tmp = pq_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(pq_path)
    return (
        f"{series} {day_s}: {len(df):,} rows, "
        f"zip={zip_path.stat().st_size/1e6:.2f} MB -> pq={pq_path.stat().st_size/1e6:.2f} MB"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="YYYY-MM-DD inclusive")
    ap.add_argument("--end", help="YYYY-MM-DD inclusive")
    ap.add_argument(
        "--align-polymarket-days",
        help="day-index range from the bitcoin4 index, e.g. 0-12 "
             "(sets --start/--end to the covering UTC calendar dates)",
    )
    ap.add_argument(
        "--series",
        nargs="+",
        default=list(SERIES),
        choices=list(SERIES),
        help="which Vision series to pull",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output root (default: data/binance_um_perp from config or btc5m/data)",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    if args.align_polymarket_days:
        lo, _, hi = args.align_polymarket_days.partition("-")
        index = (ROOT / cfg["paths"]["index"]).resolve()
        start, end = polymarket_calendar_span(index, int(lo), int(hi or lo))
        print(f"Polymarket days {lo}-{hi or lo} -> calendar {start} .. {end} UTC", flush=True)
    else:
        if not args.start or not args.end:
            ap.error("provide --start/--end or --align-polymarket-days")
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)

    out = args.out or (ROOT / "data" / "binance_um_perp")
    raw_dir = out / "raw"
    parquet_dir = out / "parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    days = list(daterange(start, end))
    print(
        f"Downloading {len(args.series)} series × {len(days)} days for {SYMBOL} "
        f"into {out}",
        flush=True,
    )
    failed = []
    t0 = time.time()
    for series in args.series:
        for day in days:
            msg = convert_day(series, day, raw_dir, parquet_dir, args.force)
            print(msg, flush=True)
            if "FAILED" in msg:
                failed.append(msg)

    # Manifest of what landed.
    rows = []
    for series in args.series:
        for day in days:
            pq = parquet_dir / series / f"{day.isoformat()}.parquet"
            z = raw_dir / series / f"{day.isoformat()}.zip"
            if pq.exists():
                df = pd.read_parquet(pq, columns=["ts"] if series != "metrics" else None)
                n = len(df)
                ts_min = float(df["ts"].min()) if "ts" in df.columns and n else None
                ts_max = float(df["ts"].max()) if "ts" in df.columns and n else None
                rows.append({
                    "series": series,
                    "calendar_day": day.isoformat(),
                    "n_rows": n,
                    "ts_min": ts_min,
                    "ts_max": ts_max,
                    "parquet_bytes": pq.stat().st_size,
                    "zip_bytes": z.stat().st_size if z.exists() else 0,
                })
    man = pd.DataFrame(rows)
    man_path = out / "manifest.parquet"
    man.to_parquet(man_path, index=False)
    man.to_csv(out / "manifest.csv", index=False)
    print(
        f"done in {(time.time() - t0)/60:.1f} min; {len(failed)} failures; "
        f"manifest -> {man_path} ({len(man)} files)",
        flush=True,
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
