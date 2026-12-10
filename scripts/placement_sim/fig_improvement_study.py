#!/usr/bin/env python3
"""
Paper figure per improvement study: wall success and final-error RMS per cell, field 11-18 marked.

    py.sh fig_improvement_study.py A [B C D] [--root ~/cbs_replay_1118/studies]

Reads <root>/<study>/<study>.csv (aggregate.py); writes paper_aic/figures/fig_study_<study>.pdf/png.
Dashed: 11-18 field (walls as run; f RMS from the lidar refine, the sim points are the true block).
Left: walls with all three blocks within 5 cm and 5 deg, simulated block (filled) and lidar
refine (open). Right: f RMS along / across, simulated block. Whiskers: bootstrap 95 % over walls.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "paper_aic" / "data" / "field"))
from common import HERE as FIELD, pal, save, use  # noqa: E402

ROOT = Path.home() / "cbs_replay_1118" / "studies"
FIELD_WALLS = 6 / 8  # 11-18 walls as run, paper_aic/data/improve lever_study
LABEL = {
    "deployed": "as deployed", "step": "Psi step = valve edge", "db05": "deadband x0.5",
    "db0": "no deadband", "cmp05": "compliance x0.5", "cmp0": "no compliance",
    "step_db0": "step + no deadband", "step_cmp0": "step + no compliance",
    "step_db0_cmp0": "step + no deadband + no compl.", "psi1116": "Psi of 11-16",
    "noise05": "cloud noise x0.5", "noise0": "no cloud noise", "angle0": "angle scale applied",
    "tip": "tip mount", "tip_ideal": "tip mount, no frame error", "off": "perception ideal",
    "ideal": "everything ideal",
}
FS = 6.5


def figure(study, root):
    T = pd.read_csv(root / study / f"{study}.csv").query("kind == 'all'")
    cells = list(dict.fromkeys(T.cell))
    if "deployed" in cells:
        cells.insert(0, cells.pop(cells.index("deployed")))
    get = T.set_index(["cell", "level", "metric"])
    y = np.arange(len(cells))[::-1]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(pal.WIDTH["onehalf"], 0.9 + 0.2 * len(cells)),
                                 sharey=True, gridspec_kw={"wspace": 0.08})
    for m, mfc, dy in (("ok_true", pal.BLUE, 0.13), ("ok_meas", "w", -0.13)):
        S = get.xs(("wall", m), level=(1, 2)).loc[cells] * 100
        a0.hlines(y + dy, S.lo, S.hi, color=pal.BLUE, lw=1.0)
        a0.plot(S.value, y + dy, "o", ms=4, mfc=mfc, mec=pal.BLUE, mew=0.6,
                label="block" if m == "ok_true" else "lidar refine")
    a0.axvline(FIELD_WALLS * 100, color=pal.GRAY, ls="--", lw=0.7)
    a0.text(FIELD_WALLS * 100, y[-1] - 0.5, " field", fontsize=FS, color=pal.GRAY, va="bottom")
    a0.set_xlim(0, 100)
    a0.set_xlabel("walls within 5 cm, 5 deg in %")
    a0.legend(loc="upper left", ncol=2, fontsize=FS, handletextpad=0.3)
    field = pd.read_csv(FIELD / "field_budget_rms.csv").query("day == 1118 and term == 'f'")
    for k, (axis, c) in enumerate((("along", pal.BLUE), ("cross", pal.OCHRE))):
        S = get.xs(("block", f"f_true_{axis}_rms_mm"), level=(1, 2)).loc[cells]
        yy = y + (0.15 if k == 0 else -0.15)
        a1.hlines(yy, S.lo, S.hi, color=c, lw=1.0)
        a1.plot(S.value, yy, "o", ms=4, mfc=c, mec="w", mew=0.4, label=axis)
        a1.axvline(field.set_index("axis").rms[axis], color=c, ls="--", lw=0.7)
    hi = T[T.metric.str.startswith("f_true_")].hi.max()
    a1.set_xlim(0, 1.15 * max(hi, field.rms.max()))
    a1.set_xlabel("final error $f$ RMS in mm")
    a1.legend(loc="upper left", ncol=2, fontsize=FS, handletextpad=0.3)
    for ax in (a0, a1):
        ax.grid(axis="y", visible=False)
    a0.set_yticks(y, [LABEL.get(c, c) for c in cells])
    a0.set_ylim(y[-1] - 0.6, y[0] + 1.1)
    save(fig, f"fig_study_{study}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT)
    o = parser.parse_args(argv)
    use()
    for study in o.study:
        figure(study, o.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
