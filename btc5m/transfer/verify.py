"""Independent audit of stored results and four-page PDF."""

import numpy as np
import pandas as pd
from pypdf import PdfReader
from study import OUT, VENUES

windows = pd.read_csv(OUT / "windows.csv")
windows = windows[windows.keep]
scores = pd.read_parquet(OUT / "scores.parquet")
assert len(scores) == len(windows) * 3 * 25 * 5
assert not scores.duplicated(["start", "venue", "rule", "case"]).any()
assert scores.fills.between(0, 2 * scores.active).all()
assert np.isfinite(scores[["score", "capture", "scale", "notional"]]).all().all()
assert (scores.capture >= 0).all()
assert (scores.loc[scores.fills == 0, "score"] == 0).all()
train = scores[(scores.day < "2026-07-21") & (scores["case"] == "base")]
test = scores[scores.day >= "2026-07-21"]
assert not set(train.start) & set(test.start)
matrix = pd.read_csv(OUT / "matrix.csv")
for src in VENUES:
    pool = train[train.venue == src].groupby("rule").mean(numeric_only=True)
    winner = pool[pool.fills >= 5].score.idxmax()
    for row in matrix[matrix.source == src].itertuples():
        assert winner == row.rule
        a = test[
            (test.venue == row.target)
            & (test.rule == winner)
            & (test["case"] == row.case)
        ]
        assert np.isclose(a.groupby("day").score.mean().mean(), row.score)
floors = pd.read_csv(OUT / "floors.csv")
assert np.isclose(
    floors[floors.floor == 5].extra.mean(),
    matrix[(matrix.source == "contrast") & (matrix["case"] == "base")].score.iloc[0],
)
pdf = PdfReader(OUT / "Strategy-transfer.pdf")
assert len(pdf.pages) == 4
for i, page in enumerate(pdf.pages, 1):
    body = page.extract_text()
    assert len(body) > 1000 and f"{i}    /    4" in body
    print("Page", i, len(body), "characters")
print("Verified", len(windows), "windows and", len(scores), "replays.")
