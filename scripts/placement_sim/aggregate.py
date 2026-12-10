#!/usr/bin/env python3
"""
One tidy csv per improvement study (study.py): per cell, per block and per wall.

    ./aggregate.py A [B ...] [--root ~/cbs_replay_1118/studies]   # -> <root>/<study>/<study>.csv

Rows: study, cell, level (block | wall), kind (all | start | neighbour | bridge), metric, value,
lo, hi, n; [lo, hi] bootstrap 95 % over walls (plan, seed). A placement the wall never reached
counts as failed. Metrics: complete (no abort), f50_{meas,true} (planar |f| < 50 mm, lidar
refine / simulated block), yaw5_{meas,true} (|yaw_f| < 5 deg), ok_{meas,true} (both); per wall
all three blocks. Block level also <term>_{along,cross}_rms_mm for b c_short c_hang c_cmd d e f
f_true (measured unless _true) and cycle_s (mean t_cycle_s of completed placements).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "cbs_replay_1118" / "studies"
SLOTS = {"c0_b0": "start", "c0_b1": "neighbour", "c1_b0": "bridge"}
TERMS = ("b", "c_short", "c_hang", "c_cmd", "d", "e", "f", "f_true")
TOL_MM, TOL_YAW = 50.0, np.radians(5.0) * 1e3  # mrad
RATES = ("complete", "f50_meas", "f50_true", "yaw5_meas", "yaw5_true", "ok_meas", "ok_true")


def load(cell_dir):
    runs = [pd.read_csv(p) for p in sorted(cell_dir.glob("*_s*.csv"))]
    if not runs:
        return None
    df = pd.concat(runs, ignore_index=True)
    full = pd.MultiIndex.from_product(
        [df[["plan", "seed"]].drop_duplicates().itertuples(index=False), SLOTS],
        names=["wall", "slot"])
    df["wall"] = list(zip(df.plan, df.seed))
    df = df.set_index(["wall", "slot"]).reindex(full).reset_index()  # unreached -> NaN row
    df["kind"] = df.slot.map(SLOTS)
    ok = df.status.eq("ok")
    df["complete"] = ok
    for src, a, c, yaw in (("meas", "f_along_mm", "f_cross_mm", "yaw_f_mrad"),
                           ("true", "f_true_along_mm", "f_true_cross_mm", "yaw_f_true_mrad")):
        df[f"f50_{src}"] = ok & (np.hypot(df[a], df[c]) < TOL_MM)
        df[f"yaw5_{src}"] = ok & (df[yaw].abs() < TOL_YAW)
        df[f"ok_{src}"] = df[f"f50_{src}"] & df[f"yaw5_{src}"]
    return df


def boot(groups, stat, n=2000, rng=None):
    """groups: per-wall (sum, count) arrays; stat(sum, count) -> value. Value, lo, hi."""
    rng = rng or np.random.default_rng(0)
    s, c = (np.array(x, float) for x in zip(*groups))
    idx = rng.integers(len(s), size=(n, len(s)))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = stat(s[idx].sum(1), c[idx].sum(1))
        value = stat(s.sum(), c.sum())
    lo, hi = np.nanpercentile(draws, [2.5, 97.5]) if np.isfinite(draws).any() else (np.nan,) * 2
    return float(value), float(lo), float(hi), int(c.sum())


def mean(s, c):
    return s / c


def rms(s, c):
    return np.sqrt(s / c)


def cell_rows(df):
    walls = list(df.groupby("wall", sort=False))
    rows = []
    for kind in ("all", *SLOTS.values()):
        part = [g if kind == "all" else g[g.kind == kind] for _, g in walls]
        for m in RATES:
            rows.append(("block", kind, m, *boot([(g[m].sum(), len(g)) for g in part], mean)))
        for t in TERMS:
            for axis in ("along", "cross"):
                col = f"f_true_{axis}_mm" if t == "f_true" else f"{t}_{axis}_mm"
                x = [g[col].dropna() if col in g else pd.Series(dtype=float) for g in part]
                rows.append(("block", kind, f"{t}_{axis}_rms_mm",
                             *boot([((v**2).sum(), len(v)) for v in x], rms)))
        x = [g.t_cycle_s[g.complete].dropna() for g in part]
        rows.append(("block", kind, "cycle_s", *boot([(v.sum(), len(v)) for v in x], mean)))
    for m in RATES:
        rows.append(("wall", "all", m, *boot([(float(g[m].all()), 1) for _, g in walls], mean)))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT)
    o = parser.parse_args(argv)
    for study in o.study:
        out = []
        for d in sorted(p for p in (o.root / study).iterdir() if p.is_dir()):
            df = load(d)
            if df is None:
                continue
            out += [(study, d.name, *r) for r in cell_rows(df)]
        T = pd.DataFrame(out, columns=["study", "cell", "level", "kind", "metric", "value", "lo",
                                       "hi", "n"])
        path = o.root / study / f"{study}.csv"
        T.round(4).to_csv(path, index=False)
        show = T[(T.kind == "all") & T.metric.isin(["ok_true", "f_along_rms_mm", "f_cross_rms_mm"])]
        print(show.pivot_table(index="cell", columns=["level", "metric"], values="value")
              .round(2).to_string())
        print("->", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
