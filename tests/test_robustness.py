from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from bess_saturation.fleet import FleetParams
from bess_saturation.robustness import Variant, foresight, run_variants
from bess_saturation.supply import FoldedModel, SupplyModel


@pytest.fixture(scope="module")
def april(spring_frame):
    d = spring_frame["date"].to_numpy()
    return spring_frame[(d >= date(2025, 4, 1)) & (d < date(2025, 4, 8))]


def test_foresight_on_repeated_days_loses_nothing(april):
    first = april[april["date"] == date(2025, 4, 1)]
    days = []
    for k in range(4):
        day = first.copy()
        day.index = day.index + pd.Timedelta(days=k)
        day["date"] = date(2025, 4, 1 + k)
        days.append(day)
    same = pd.concat(days)
    r = foresight(same, FleetParams(duration_h=2.0))
    assert r["days"] == 3 and r["ratio"] == pytest.approx(1.0)


def test_foresight_is_bounded_by_perfect_foresight(april):
    r = foresight(april, FleetParams(duration_h=2.0))
    assert r["days"] == 6
    assert r["previous_day_per_mw"] <= r["perfect_per_mw"]


def test_variants_table(spring_frame, april):
    model = SupplyModel.fit(spring_frame, blocks=24, n_bins=10)
    variants = [Variant("main", "main", april, model, 1.0),
                Variant("oof", "out of fold", april, FoldedModel.fit(spring_frame, blocks=24, n_bins=10), 1.0),
                Variant("flat", "no impact", april, model, 0.0)]
    t = run_variants(variants, powers_gw=(0.0, 2.0, 6.0))
    assert len(t) == 9
    assert (t.loc[t["power_gw"] == 0, "change_vs_first_mw"] == 0).all()
    for name in ("main", "oof"):
        g = t[t["variant"] == name].sort_values("power_gw")
        assert np.all(np.diff(g["revenue_per_mw"]) < 0)
    flat = t[t["variant"] == "flat"]["revenue_per_mw"]
    assert flat.max() - flat.min() < 1e-6 * flat.max()
