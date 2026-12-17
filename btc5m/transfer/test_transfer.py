import numpy as np
import pandas as pd
from study import limit_inventory, seconds, simulate


def test_boundary_direction_and_empty_bins():
    tape = pd.DataFrame(
        {
            "t": [99, 100, 100.2, 101, 101.9, 400],
            "p": [9, 2, 3, 4, 5, 10],
            "buy": [1, 1, 0, 1, 1, 0],
        }
    )
    p, hi, lo, n = seconds(tape, 100)
    assert n == 4 and p[0] == 3 and p[-1] == 5
    assert hi[0] == 2 and lo[0] == 3 and hi[1] == 5 and np.isinf(lo[1])
    assert seconds(tape.iloc[:0], 100)[3] == 0


def test_inventory_expiry_and_symmetry():
    yes = np.ones((1, 10), bool)
    no = ~yes
    b, a = limit_inventory(yes, no, 5)
    assert b.tolist() == [[True] * 3 + [False] * 3 + [True] * 3 + [False]]
    assert np.array_equal(limit_inventory(no, yes, 5)[1], b)
    assert not a.any() and yes.all()


def test_touch_mark_and_training_isolation():
    first = 100 + np.arange(300) % 2
    p = np.full(300, 100.0)
    p[65:] = 102

    def window(x):
        return x, np.full(300, -np.inf), np.full(300, np.inf)

    tape = [window(first), window(p)]
    tape[1][2][60] = 99.0
    meta = pd.DataFrame({"day": ["2026-07-11", "2026-07-24"], "start": [0, 300]})
    x = simulate(tape, meta, "Spot", tape)
    r = x[(x.rule == "fixed-1") & (x.start == 300)].set_index("case")
    assert r.loc["base", "scale"] == 1
    assert r.loc["base", "score"] == 3 and r.loc["base", "fills"] == 1
    assert r.loc["strict", "fills"] == 0 and r.loc["short", "score"] == 1
    assert r.loc["base", "capture"] == 1
