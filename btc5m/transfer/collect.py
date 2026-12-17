"""Build matched trade tapes. Run from btc5m."""

import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, "src/convert")
from convert import clock_offset, decode, trades_table

root = Path("data/transfer")
root.mkdir(parents=True, exist_ok=True)
index = pd.read_csv(next(Path("..").glob("bitcoin*/bitcoin4*index.csv")))
sample = index[(index.start_unix % 7200 == 4800) & (index.start_unix >= 1783728000)]


def collect(task):
    venue, key, url = task
    path = root / f"{venue}_{key}.parquet"
    if path.exists():
        return
    for retry in range(3):
        try:
            response = requests.get(url, timeout=75)
            response.raise_for_status()
            if venue == "PM":
                header, d = decode(response.content)
                assert int(header["start_unix"]) == key and not d["truncated"]
                t = trades_table(header["slug"], d, clock_offset(d)[0])
                t = t[~t.paired & t.up_side.isin(["buy", "sell"])]
                df = pd.DataFrame(
                    {"t": t.ts, "p": t.up_price, "buy": t.up_side == "buy"}
                )
            else:
                z = zipfile.ZipFile(io.BytesIO(response.content))
                df = pd.read_csv(
                    z.open(z.namelist()[0]),
                    header=None,
                    skiprows=int(venue == "Perp"),
                    usecols=[1, 5, 6],
                )
                df.columns = ["p", "t", "maker"]
                df["t"] /= 1e6 if venue == "Spot" else 1e3
                df["buy"] = ~df.pop("maker")
                assert abs(df.t.min() - pd.Timestamp(key, tz="UTC").timestamp()) < 60
                df = df[(df.t % 7200 >= 4800) & (df.t % 7200 < 5100)]
            df.sort_values("t", kind="stable").to_parquet(path, index=False)
            print(venue, key, len(df), flush=True)
            return
        except (
            requests.RequestException,
            zipfile.BadZipFile,
            ValueError,
            OSError,
        ) as e:
            print("retry", venue, key, str(e)[:65], flush=True)
            time.sleep(2)
    raise ValueError(key)


if __name__ == "__main__":
    tasks = [
        (
            v,
            k,
            f"https://data.binance.vision/data/{s}/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{k}.zip",
        )
        for k in sorted(set(sample.start_utc.str[:10]))
        for v, s in [("Spot", "spot"), ("Perp", "futures/um")]
    ]
    tasks += [("PM", r.start_unix, r.url) for r in sample.itertuples()]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(collect, tasks))
