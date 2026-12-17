"""Rebuild the four-page research report from output/transfer tables."""

import pandas as pd
from layout import OUT, end, link, page, pdf, table, text


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


matrix = read("matrix")
base = matrix[matrix["case"] == "base"].set_index(["source", "target"])
cases = matrix[matrix.source == "contrast"].set_index("case")
fmt = lambda x: f"{x:+.2f}"


def interval(row):
    return f"[{row.lo:+.2f}, {row.hi:+.2f}]"


def design():
    page(2, "Design and evidence", "One quoting test across three markets")
    text(
        "A Bitcoin spot trade exchanges the asset. A perpetual future tracks its price without expiring. A five-minute Up share pays either $1 or $0. Matching clock time gives the three markets common Bitcoin news while leaving their payoff structures intact.",
        "lead",
    )
    text("What the feeds actually show", "head")
    rows = []
    for r in read("tapes").itertuples():
        rows.append(
            [
                r.venue,
                f"{r.prints:,.0f}",
                f"{r.median_prints:,.0f}",
                f"{r.active_seconds:.1%}",
                f"${r.scale:.4f}",
            ]
        )
    table(
        ["Market", "Records", "Median / window", "Active seconds", "Risk unit"],
        rows,
        [94, 94, 118, 116, 94],
    )
    text(
        "Evaluation dates only. Active seconds contain at least one trade record. A risk unit is the training root mean square of one-second price changes, in dollars per BTC or per Up share. Binance aggregates trades, so record counts cannot establish relative order-book depth.",
        "small",
    )
    text("How a rule travels", "head")
    text(
        "Each rule quotes both sides of the latest trade. We tried half-widths of 0.5, 1, 1.5, 2 and 3 risk units. We transfer the family and multiplier, calibrating the risk unit and price grid to each destination."
    )
    table(
        ["Family", "What changes from a fixed quote"],
        [
            ["Fixed", "Hold the half-width constant throughout the window."],
            ["Rolling", "Size the width from the preceding 30 seconds of volatility."],
            ["Quiet", "Pause when 30-second volatility exceeds the training unit."],
            ["Capped", "Stop adding to a position at three net outstanding units."],
            ["External", "Shift the center with the latest move on a related market."],
        ],
        [106, 410],
        height=21,
    )
    text(
        "External uses the perpetual for spot and spot for the other two. A one-unit reference move shifts the quote by half a destination unit, capped at one. This simple signal is a benchmark for using another market’s price.",
        "small",
    )
    text("How we score a quote", "head")
    text(
        "We quote once a second from seconds 60 through 283. An aggressive trade reaching a quote counts as one fill per side at most. Five seconds after the quote expires, we value a buy at the latest trade minus our bid, and a sale at our ask minus that trade. We sum these values in risk units. Unfilled orders score zero. A score of zero is also what sitting out earns."
    )
    text(
        "We chose the highest training score among rules averaging at least five fills per window. This activity requirement keeps very sparse policies from winning simply by rarely quoting. Page 3 tests how much that choice matters."
    )
    end()


def opening():
    page(
        1,
        "Research question and finding",
        "Do Bitcoin market-making strategies travel?",
    )
    text(
        "David Lee, Shane Williams, Kidus Giday   /   COS 473 final research report",
        "small",
    )
    text(
        "Binance spot and perpetual futures selected the same quoting rule. Moving that rule to Polymarket cost an estimated <b>1.41 risk units per window</b> relative to local tuning. The 95% interval ran from −1.30 to +3.98, leaving the direction of the effect uncertain.",
        "lead",
    )
    text(
        "The strongest clue came from how we measured performance. Across 25 rules, spot and Polymarket ranked strategies almost identically by gross value per window (rank correlation 0.97). When we measured value per fill, agreement fell to 0.37. Rules that trade less often can look good in any market where filling an order tends to precede an unfavorable price move."
    )
    text("What should transfer?", "head")
    text(
        "We asked whether a market maker can reuse a policy selected on one Bitcoin market after adjusting for the typical price move on another. We hypothesized that moving between the two continuous Binance markets would cost less than moving from either one to a five-minute binary contract. We measured cost against a policy chosen locally before evaluation."
    )
    text(
        "Our original study asked whether Bitcoin information improved Polymarket forecasts. The Bitcoin-only model scored worse than the market midpoint (Brier 0.1657 versus 0.1553), yet selective quoting reduced simulated losses. That puzzle led us to study how quoting rules travel."
    )
    text(
        "A risk unit is the size of a typical one-second move on the destination market. For Polymarket it was 2.70 cents per share. We score all simulated fills in a window together. That keeps the choice of how often to quote in the comparison."
    )
    text("The transfer matrix", "head")
    venues = ["Spot", "Perp", "PM"]
    rows = [
        [name] + [fmt(base.loc[(v, t), "score"]) for t in venues]
        for v, name in zip(
            venues,
            [
                "Spot  /  Quiet × 2",
                "Perpetual  /  Quiet × 2",
                "Polymarket  /  External × 3",
            ],
        )
    ]
    table(
        ["Selected on  /  rule", "Test on spot", "Test on perp", "Test on PM"],
        rows,
        [206, 104, 104, 102],
        [(1, 1), (2, 2), (3, 3)],
        27,
    )
    text(
        "Five-second gross markout in destination risk units per window, averaged equally across evaluation dates. Higher is better. Shading identifies local choices. PM denotes Polymarket Up. The first two rows represent the same policy, so they provide one comparison on PM.",
        "small",
    )
    text(
        "Read down each column. On Polymarket, local tuning reduced the loss from 5.82 to 4.41 units. In reverse, the Polymarket rule also lost slightly less on both Binance markets. Neither reverse difference excluded zero. All three local policies lost value even before fees."
    )
    end()


def evidence():
    page(3, "Comparisons and robustness", "Trading less can look like better trading")
    text(
        "All 25 rules had negative average five-second scores on each venue. Rank correlations between fill count and score ranged from −0.97 to −0.96. A rule could rise in the rankings simply by filling fewer orders.",
        "lead",
    )
    text("Do the same rules rise to the top?", "head")
    agree = read("agreement").set_index(["metric", "pair"])
    rows = []
    for key, name in [
        ("Spot-Perp", "Spot and perpetual"),
        ("Spot-PM", "Spot and Polymarket"),
        ("Perp-PM", "Perpetual and Polymarket"),
    ]:
        a, b = [agree.loc[(m, key)] for m in ("window", "fill")]
        rows.append([name, f"{a.rho:.3f}", f"{b.rho:.3f}", interval(b)])
    table(
        ["Market pair", "Per window", "Per fill", "95% interval, per fill"],
        rows,
        [190, 92, 78, 156],
    )
    text(
        "Exploratory Spearman correlations of the 25 rule rankings on evaluation dates. A value of 1 means identical rankings. Each rule’s per-fill score divides its total marked value by its total fills. Intervals resample the same dates across venues.",
        "small",
    )
    text(
        "On a per-fill basis, agreement between the two Binance markets exceeded their average agreement with Polymarket by 0.37 (95% interval 0.12 to 0.74). Repeating selection on this basis picked rolling volatility on all three markets, with different widths: 1 unit for spot, 1.5 for perpetual and 0.5 for Polymarket. This comparison still depends on which orders fill."
    )
    text("How stable is the primary result?", "head")
    text(
        "For each transfer we subtract the imported rule’s score from the local score. We then compare the average penalty into Polymarket with the average penalty between Binance venues. The latter is exactly zero in the primary test because both chose the same rule."
    )
    rows = [
        [name, fmt(cases.loc[k].score), interval(cases.loc[k])]
        for k, name in [
            ("base", "Main test, five seconds"),
            ("strict", "Trade must pass the quote"),
            ("delay", "One-second information delay"),
            ("short", "Mark after one second"),
            ("long", "Mark after fifteen seconds"),
        ]
    ]
    table(
        ["Replay assumption", "Extra loss on PM", "95% interval"],
        rows,
        [240, 134, 142],
        height=21,
    )
    text(
        "Positive values favor local tuning on PM relative to transfers within Binance. Each row changes one assumption and keeps all selected rules frozen. The one-second mark is an exploratory comparison among several horizons.",
        "small",
    )
    text(
        "The estimated penalty was positive on five of seven dates but reversed with delayed information. Selection also depended on the activity requirement. At two fills per training window, every venue chose Quiet × 3 and the transfer penalty vanished. Raising the floor from five to ten reduced the estimate from 1.41 to 0.93 units."
    )
    end()


def conclusion():
    page(4, "Conclusion and limits", "What a market maker can reuse")
    text(
        "The two Binance markets agreed on a quoting policy. Our test did not establish that moving it to Polymarket imposed a reliable additional cost. The evidence for specialization was stronger when we compared the quality of individual fills across the entire strategy grid.",
        "lead",
    )
    text("Why a wider quote can still lose", "head")
    text(
        "On Polymarket, the locally selected rule earned an apparent 19.35 risk units per window against the price seen when quoting. Subsequent price changes more than erased that distance. The average fill finished about 0.78 units underwater, or roughly 2.1 cents per Up share. This is consistent with adverse selection. For example, a buyer can reach our ask just before prices rise."
    )
    text(
        "A useful control keeps the width at three units and removes the spot signal. Across the 83 evaluation windows, this fixed rule scored −5.40 versus −4.42 for the external rule. It also filled more often (6.02 versus 5.67). These pooled averages suggest the signal changed the mix of fills. They cannot isolate a forecasting advantage."
    )
    text("Scope of the evidence", "head")
    text(
        "We sampled 203 five-minute windows every two hours at minute 20 of odd UTC hours, July 11–27, 2026. July 11–20 supplied 120 selection windows. July 21–27 supplied 83 evaluation windows. The final date ended one window early. The dates overlap earlier project analyses, making this a retrospective test. We resampled seven paired UTC days 20,000 times with fixed training choices. Seven dates offer limited evidence about other market conditions."
    )
    text(
        "A trade reaching a price does not guarantee that our order would fill. The replay lacks queue position, executable exits and market impact. It ignores fees, rebates and terminal settlement. Last trades can be stale or bounce between bid and ask. Different trade feeds, price grids and binary payoffs prevent us from attributing the differences to liquidity alone."
    )
    text("The next test", "head")
    text(
        "Collect synchronized order books on fresh dates, compare quotes at matched fill rates and measure depth before each decision. Within each venue, compare shallow and deep periods at similar volatility. That would test whether depth predicts transfer losses after controlling for contract design."
    )
    text("Data and reproducibility", "head")
    link(
        "Project repository   /   github.com/swish22/Final-project",
        "https://github.com/swish22/Final-project",
    )
    link(
        "Binance public data   /   BTCUSDT spot and USD-M futures aggregate trades",
        "https://github.com/binance/binance-public-data",
    )
    link(
        "Polymarket   /   bitcoin4 capture index and field definitions in the project repository",
        "https://github.com/swish22/Final-project/tree/main/bitcoin4_5_first17d_urls_and_format",
    )
    end()


if __name__ == "__main__":
    opening()
    design()
    evidence()
    conclusion()
    pdf.save()
