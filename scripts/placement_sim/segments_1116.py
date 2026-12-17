#!/usr/bin/env python3
"""
11-16 transfer starts for run_wall --day 1116.

The joint state 1 s before the first trajectory of each wall placement's SubTreePlaceBlock, as
extract_replay.py cuts the 11-18 transfer segments.

    ./segments_1116.py [--cache ~/cbs_analysis_1117/error_budget] [--out ~/cbs_replay_1116]

Input: the 11-16 budget cache (allres3.pkl, d_<run>.pkl: joint states and BT events). One-sample
npz per placement, <run>_<slot>_transfer.npz, joints by name.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

PLANS = ("wall_2_1", "wall_2_1_rot90", "wall_2_1_store")


def starts(ev, name):
    return [t for t, n, a, b in ev if n == name and (a, b) == ("IDLE", "RUNNING")]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / "cbs_analysis_1117" / "error_budget"
    )
    parser.add_argument("--out", type=Path, default=Path.home() / "cbs_replay_1116")
    o = parser.parse_args()
    o.out.mkdir(parents=True, exist_ok=True)
    rows = pickle.load(open(o.cache / "allres3.pkl", "rb"))
    for run in sorted({a["run"] for a in rows if a["plan"] in PLANS}):
        d = pickle.load(open(o.cache / f"d_{run}.pkl", "rb"))
        names, t, q = list(d["names"]), np.asarray(d["js_t"]), np.asarray(d["js_q"])
        for a in (a for a in rows if a["run"] == run and a["plan"] in PLANS):
            ps = max(s for s in starts(d["ev"], "SubTreePlaceBlock") if s < a["tw"])
            t0 = (
                min(s for s in starts(d["ev"], "FollowJointTrajectory") if s > ps) - 1.0
            )
            q0 = np.array([np.interp(t0, t, q[:, i]) for i in range(len(names))])
            n = len(names)
            np.savez(
                o.out / f"{run}_{a['slot']}_transfer.npz",
                t=[0.0],
                names=np.array(names),
                q=q0[None],
                dq=np.zeros((1, n)),
                u=np.zeros((1, 5)),
                ctrl_active=[False],
                payload=880.0,
                run=run,
                slot=a["slot"],
                plan=a["plan"],
                type="transfer",
                t0_abs=t0,
            )
            print(
                f"{run} {a['plan']:15s} {a['slot']} t0 {t0:.2f} (tw - {a['tw'] - t0:.1f} s) "
                f"q1 {q0[names.index('theta1_slewing_joint')]:+.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
