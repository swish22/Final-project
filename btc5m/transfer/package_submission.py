"""Create a focused submission zip outside Git and verify it in a fresh directory."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

repo = Path.cwd().parent
target = repo.parent / "COS473-Strategy-Transfer.zip"
patterns = [
    "README.md",
    "bitcoin*/bitcoin4_first17d_index.csv",
    "bitcoin*/FORMAT.md",
    "btc5m/src/**/*.py",
    "btc5m/tests/test_core.py",
    "btc5m/requirements.txt",
    "btc5m/transfer/*.py",
    "btc5m/transfer/README.md",
    "btc5m/transfer/requirements.txt",
    "btc5m/output/transfer/*.csv",
    "btc5m/output/transfer/*.npz",
    "btc5m/output/transfer/*.parquet",
    "btc5m/output/transfer/Strategy-transfer.pdf",
]
files = sorted({p for pattern in patterns for p in repo.glob(pattern)})
with TemporaryDirectory() as tmp:
    temp = Path(tmp) / target.name
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(repo))
    with ZipFile(temp) as z:
        assert z.testzip() is None
        z.extractall(tmp)
    wd = Path(tmp) / "btc5m"
    for args in [
        ["-m", "pytest", "-q", "transfer/test_transfer.py", "tests/test_core.py"],
        ["transfer/study.py", "--snapshot"],
        ["transfer/diagnostics.py", "--snapshot"],
        ["transfer/report.py"],
        ["transfer/verify.py"],
    ]:
        subprocess.run([sys.executable, "-B", *args], cwd=wd, check=True)
    for f in Path("output/transfer").glob("*.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(f), pd.read_csv(wd / f))
    target.write_bytes(temp.read_bytes())
print(target, len(files), "files", target.stat().st_size, "bytes")
