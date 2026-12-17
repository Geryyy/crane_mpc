#!/usr/bin/env python3
"""
Calibration gate (issue 363 step 7): run_wall csvs against the 11-18 field budget.

    ./gate.py RUN.csv [...] [--out gate.csv] [--day 1116]

RMS per term and axis over all placements of all seeds, bootstrap 95 % interval over seeds,
next to the field RMS and its interval (`paper_aic/data/field/field_budget_rms.csv`, --day).
11-16: out-of-sample test of a model fitted on 11-18 (run_wall --day 1116), not a fit target.
Pass: the sim RMS inside the field interval. Pitch and contact offset: the neighbour rows.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIELD = Path(__file__).resolve().parents[5] / "paper_aic" / "data" / "field"
TERMS = ("b", "c_short", "c_hang", "c_cmd", "d", "e", "f")
FIELD_PITCH = (0.942, 0.925, 0.924)  # m, run2/3/5 c0_b1, budget_per_placement_1118.csv
# budget18.split takes the block to K0 at z = 0 (k0(P, 0)) on a truck rolled -20 mrad: c_hang
# carries -20 mrad x block height (13 / 25 mm at course / bridge level), c_cmd the opposite.
# Field RMS [chi2 95 %] with the true height; raw: 16.1 / 16.0 and 9.7 / 11.3 mm.
FIELD_FIX = {
    ("c_hang", "along"): (8.1, 5.6, 14.8),
    ("c_hang", "cross"): (6.6, 4.6, 12.1),
    ("c_cmd", "along"): (9.1, 6.3, 16.6),
    ("c_cmd", "cross"): (4.9, 3.3, 8.9),
}


def rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x**2))) if len(x) else np.nan


def boot(df, col, stat, n=2000, rng=np.random.default_rng(0)):
    groups = [g[col].to_numpy() for _, g in df.groupby(["plan", "seed"])]
    draws = [
        stat(
            np.concatenate(
                [groups[i] for i in rng.integers(len(groups), size=len(groups))]
            )
        )
        for _ in range(n)
    ]
    return np.nanpercentile(draws, [2.5, 97.5])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--day",
        type=int,
        choices=(1118, 1116),
        default=1118,
        help="field day; 1116 has no pitch row",
    )
    o = parser.parse_args(argv)
    df = pd.concat([pd.read_csv(p) for p in o.csv], ignore_index=True)
    field = pd.read_csv(FIELD / "field_budget_rms.csv").query("day == @o.day")
    walls = df.groupby(["plan", "seed"]).status.agg(
        lambda s: (s == "ok").all() and len(s) == 3
    )
    rows = []
    for term in TERMS:
        for axis in ("along", "cross"):
            col = f"{term}_{axis}_mm"
            f = field.query("term == @term and axis == @axis").iloc[0].copy()
            if o.day == 1118 and (term, axis) in FIELD_FIX:
                f["rms"], f["lo"], f["hi"] = FIELD_FIX[term, axis]
            x = df[col] if col in df else pd.Series(dtype=float)
            s = rms(x)
            lo, hi = boot(df, col, rms) if col in df else (np.nan, np.nan)
            rows.append(
                dict(
                    term=term,
                    axis=axis,
                    sim=s,
                    sim_lo=lo,
                    sim_hi=hi,
                    n=int(x.notna().sum()),
                    field=f.rms,
                    field_lo=f.lo,
                    field_hi=f.hi,
                    field_n=int(f.n),
                    passed=bool(f.lo <= s <= f.hi),
                )
            )
    nb = df[df.slot == "c0_b1"]
    if o.day == 1118 and "pitch_m" in nb and nb.pitch_m.notna().any():
        lo, hi = boot(nb, "pitch_m", np.nanmean)
        fp = np.array(FIELD_PITCH)
        rows.append(
            dict(
                term="pitch_m",
                axis="mean",
                sim=nb.pitch_m.mean(),
                sim_lo=lo,
                sim_hi=hi,
                n=int(nb.pitch_m.notna().sum()),
                field=fp.mean(),
                field_lo=fp.min(),
                field_hi=fp.max(),
                field_n=3,
                passed=bool(fp.min() - 0.01 <= nb.pitch_m.mean() <= fp.max() + 0.01),
            )
        )
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(
        out.to_string(
            index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.1f}"
        )
    )
    print(
        f"walls complete {int(walls.sum())}/{len(walls)}; placements ok "
        f"{int((df.status == 'ok').sum())}/{len(df)}; failures "
        f"{df.status[df.status != 'ok'].value_counts().to_dict()}"
    )
    if o.out:
        out.to_csv(o.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
