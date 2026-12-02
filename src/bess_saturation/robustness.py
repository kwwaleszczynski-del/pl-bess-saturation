"""How much the headline numbers depend on choices the main run fixes.

Each variant replays the 2-hour fleet at 0, 1, 2, 5 and 10 GW with one choice changed: the price series (SDAC
instead of RCE, with its own curves and impact scale), the base year (2024 from 14 June, 2026 to date; revenue is
annualised), the impact scale (ends of its bootstrap interval), out-of-fold curves (``supply.FoldedModel``) or a finer
representation of the price response (160 segments instead of 40). ``foresight`` compares perfect foresight with
yesterday's optimal schedule replayed on today's prices for a price-taking battery.

Usage:
    table = run_variants([Variant("main", "as published", frame, model, 0.84)], workers=8)
    fs = foresight(frame, FleetParams(duration_h=2))
"""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from bess_saturation.analysis import summarise
from bess_saturation.fleet import FleetParams, complete_days, dispatch_day, simulate
from bess_saturation.supply import INTERVAL_H

log = logging.getLogger(__name__)

POWERS_GW = (0.0, 1.0, 2.0, 5.0, 10.0)


@dataclass(frozen=True)
class Variant:
    name: str              # key in results/robustness.csv
    label: str             # what changed, for tables
    frame: pd.DataFrame
    model: object          # SupplyModel or FoldedModel
    scale: float
    segments: int = 40
    duration_h: float = 2.0


def _run(task: tuple[Variant, float]) -> dict:
    v, gw = task
    res = simulate(v.frame, v.model, FleetParams(duration_h=v.duration_h), gw * 1000, v.scale, segments=v.segments)
    row = summarise(res)
    return {"variant": v.name, "label": v.label, "duration_h": v.duration_h, "power_gw": gw, "scale": v.scale,
            "segments": v.segments, "days": row["days"], "revenue_per_mw": row["revenue_per_mw"], "spread_after": row["spread_after"],
            "neg_hours_after": row["neg_hours_after"], "evening_after": row["evening_after"],
            "cycles_per_day": row["cycles_per_day"]}


def run_variants(variants: list[Variant], powers_gw=POWERS_GW, workers: int = 1) -> pd.DataFrame:
    """One row per (variant, fleet power); ``change_vs_first_mw`` is relative to the variant's own 0 GW revenue."""
    tasks = [(v, float(gw)) for v in variants for gw in powers_gw]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_run, tasks))
    else:
        rows = [_run(t) for t in tasks]
    out = pd.DataFrame(rows)
    first = out[out["power_gw"] == 0].set_index("variant")["revenue_per_mw"]
    out["change_vs_first_mw"] = out["revenue_per_mw"] / out["variant"].map(first) - 1
    for v in variants:
        g = out[out["variant"] == v.name].set_index("power_gw")["revenue_per_mw"]
        log.info("%s: %s", v.name, ", ".join(f"{gw:g} GW {r / 1000:.0f}k" for gw, r in g.items()))
    return out


def foresight(frame: pd.DataFrame, params: FleetParams) -> dict:
    """Price-taker revenue per MW and year with perfect foresight and with yesterday's schedule.

    The day-ahead price is not known when bids are placed, so perfect foresight is an upper bound. The naive
    alternative replays the previous day's optimal charge and discharge pattern (same local quarter-hours, so the
    state of charge ends where it started) on today's prices. Only days of 96 quarter-hours whose previous day also
    has 96 are compared (daylight-saving days are skipped); both strategies are scored on the same days.
    """
    days = complete_days(frame)
    f = frame[np.isin(frame["date"].to_numpy(), days)]
    groups = f.groupby("date").indices
    schedules, prices = {}, {}
    for day, idx in groups.items():
        p = f["price"].to_numpy()[idx]
        if len(p) != 96:
            continue
        sol = dispatch_day(p[:, None], params)
        schedules[day], prices[day] = (sol.charge, sol.discharge), p
    dt, deg = INTERVAL_H, params.degradation_cost
    perfect, naive = [], []
    for day, p in prices.items():
        prev = day - timedelta(days=1)
        if prev not in schedules:
            continue
        for sched, out in ((schedules[day], perfect), (schedules[prev], naive)):
            c, d = sched
            out.append(float(np.sum(p * (d - c)) * dt - deg * np.sum(d) * dt))
    n = len(perfect)
    per_year = 365.0 / n if n else float("nan")
    result = {"duration_h": params.duration_h, "days": n, "perfect_per_mw": sum(perfect) * per_year,
              "previous_day_per_mw": sum(naive) * per_year}
    result["ratio"] = result["previous_day_per_mw"] / result["perfect_per_mw"] if n else float("nan")
    return result
