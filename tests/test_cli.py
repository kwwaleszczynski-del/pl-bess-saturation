from __future__ import annotations

import argparse
from datetime import date

from conftest import synthetic, write_cache

from bess_saturation.cli import load_frame


def test_frame_ends_the_day_before_today_whatever_the_cache_holds(tmp_path):
    prices, mix = synthetic(date(2025, 3, 1), date(2025, 4, 1), seed=5)
    for name, frame in (("mix", mix), ("rce", prices), ("sdac", prices.assign(price=prices["price"] + 10))):
        write_cache(tmp_path, name, frame)
    args = argparse.Namespace(data_dir=tmp_path, offline=True)
    frame, meta, sdac = load_frame(args, date(2025, 3, 20))
    assert max(frame["date"]) == date(2025, 3, 19) and min(frame["date"]) == date(2025, 3, 1)
    assert meta["last_day"] == "2025-03-19"
    assert len(sdac) == len(frame) and (sdac["price"] - frame["price"]).round(6).eq(10).all()
