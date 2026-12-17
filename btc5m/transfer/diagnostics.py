"""Secondary comparisons. Run after study.py from btc5m."""

import numpy as np
import pandas as pd
from study import OUT, SPLIT, VENUES, load


def diagnostics():
    meta, tapes = load()
    data = pd.read_parquet(OUT / "scores.parquet")
    base = data[data["case"] == "base"].copy()
    base["family"] = base.rule.str.split("-").str[0]
    train = base[base.day < SPLIT]
    test = base[base.day >= SPLIT]
    fit = train.groupby(["venue", "rule", "family"], as_index=False)[
        ["score", "fills"]
    ].mean()
    summary = []
    for v in VENUES:
        price, hi, lo = np.array(tapes[v]).transpose(1, 0, 2)
        keep = (meta.day >= SPLIT).to_numpy()
        observed = (np.isfinite(hi) | np.isfinite(lo))[keep]
        scale = train[train.venue == v].scale.iloc[0]
        summary.append(
            [
                v,
                meta.loc[keep, v].sum(),
                meta.loc[keep, v].median(),
                observed.mean(),
                scale,
                np.sqrt(np.mean(np.diff(price[keep], axis=1)[:, 29:] ** 2)),
            ]
        )
    pd.DataFrame(
        summary,
        columns=[
            "venue",
            "prints",
            "median_prints",
            "active_seconds",
            "scale",
            "test_rms",
        ],
    ).to_csv(OUT / "tapes.csv", index=False)
    a = fit[fit.fills >= 5]
    fam = a.loc[a.groupby(["venue", "family"]).score.idxmax()]
    perf = test.groupby(["venue", "rule"], as_index=False)[
        ["score", "fills", "capture"]
    ].mean()
    fam.merge(perf, on=["venue", "rule"], suffixes=("_train", "_test")).to_csv(
        OUT / "families.csv", index=False
    )
    # Secondary estimand: choose rules and evaluate by pooled gross value per fill.
    a = a.copy()
    a["per_fill"] = a.score / a.fills
    winner = a.loc[a.groupby("venue").per_fill.idxmax()].set_index("venue").rule
    ratios = perf.set_index(["venue", "rule"])
    ratios = ratios.score / ratios.fills
    rows = []
    for src in VENUES:
        for dest in VENUES:
            r = ratios[dest, winner[src]]
            rows.append([src, dest, winner[src], r, ratios[dest, winner[dest]] - r])
    pd.DataFrame(rows, columns=["source", "target", "rule", "per_fill", "loss"]).to_csv(
        OUT / "per_fill.csv", index=False
    )
    # Use mean ranks for ties. Include the entire grid regardless of fill floor.
    ranks = perf.pivot(index="rule", columns="venue", values="score").rank(
        ascending=False
    )
    ranks.to_csv(OUT / "ranks.csv")
    ranks.corr().to_csv(OUT / "rank_correlation.csv")
    # Exploratory paired date bootstrap for rank agreement across all rules.
    from scipy.stats import rankdata

    draws = np.random.default_rng(473).integers(7, size=(20000, 7))
    weights = np.stack([(draws == i).sum(1) for i in range(7)], axis=1)
    weights = np.vstack([np.ones(7), weights])

    def aggregate(field):
        f = (
            test.groupby(["day", "venue", "rule"])[field]
            .sum()
            .unstack(["venue", "rule"])
        )
        return np.stack([weights @ f[v].to_numpy() for v in VENUES], axis=1)

    score, count = aggregate("score"), aggregate("fills")

    def corr(a, b):
        a = a - a.mean(-1, keepdims=True)
        b = b - b.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

    checks = []
    for metric, values in [("window", score), ("fill", score / count)]:
        r = rankdata(values, axis=-1)
        x, y, z = [corr(r[:, a], r[:, b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
        for pair, arr in zip(
            ["Spot-Perp", "Spot-PM", "Perp-PM", "difference"],
            [x, y, z, x - (y + z) / 2],
        ):
            checks.append([metric, pair, arr[0], *np.quantile(arr[1:], [0.025, 0.975])])
    pd.DataFrame(checks, columns=["metric", "pair", "rho", "lo", "hi"]).to_csv(
        OUT / "agreement.csv", index=False
    )
    perf.groupby("venue")[["score", "fills"]].corr("spearman").to_csv(
        OUT / "activity.csv"
    )
    daily = test.groupby(["venue", "rule", "day"]).score.mean()
    rows = []
    for floor in [0, 2, 5, 10, 15]:
        eligible = fit[fit.fills >= floor]
        best = (
            eligible.loc[eligible.groupby("venue").score.idxmax()]
            .set_index("venue")
            .rule
        )
        if len(best) < 3:
            continue

        def loss(s, t, best=best):
            return daily[t, best[t]] - daily[t, best[s]]

        pm = (loss("Spot", "PM") + loss("Perp", "PM")) / 2
        coin = (loss("Spot", "Perp") + loss("Perp", "Spot")) / 2
        for day in pm.index:
            rows.append(
                [floor, *best[VENUES], day, pm[day], coin[day], pm[day] - coin[day]]
            )
    pd.DataFrame(
        rows, columns=["floor", *VENUES, "day", "to_pm", "within_binance", "extra"]
    ).to_csv(OUT / "floors.csv", index=False)


if __name__ == "__main__":
    diagnostics()
