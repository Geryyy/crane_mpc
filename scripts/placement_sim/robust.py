#!/usr/bin/env python3
"""
Lever ranking against the two fitted sources, slew creep and in-hand bias.

Five study cells with either source scaled x0.5 / x1.5, 3 plans x 20 seeds as study.py.

    ./robust.py --workers 20       # needs study.py on PYTHONPATH when run from outside this dir
    ./robust.py --list

Results <root>/<variant>/<study>/<cell>/<plan>_s<seed>.csv, flags.txt and REV pinned as study.py.
The scale multiplies the cell's own value: B/off has no bias, so its bias variants are not run.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import study

CELLS = ("A/deployed", "A/cmp0", "A/step_db05", "B/off", "C/scan_tip_dep")
VARIANTS = {
    f"{k}{t}": (flag, s)
    for k, flag in (("creep", "--chain-creep"), ("bias", "--in-hand-bias"))
    for t, s in (("05", 0.5), ("15", 1.5))
}
ROOT = study.ROOT.with_name("studies_v5_robust")


def scaled(flags, flag, s):
    """Last `flag` value x s (no value = 1), or None if that changes nothing."""
    if flag not in flags:
        return None
    i = len(flags) - 1 - flags[::-1].index(flag)
    has = i + 1 < len(flags) and not flags[i + 1].startswith("--")
    v = float(flags[i + 1]) if has else 1.0
    return (
        None if v * s == v else flags[: i + 1] + [f"{v * s:g}"] + flags[i + 1 + has :]
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--cells", default=",".join(CELLS))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--plans", default=",".join(study.PLANS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--list", action="store_true")
    o = parser.parse_args(argv)
    rev = study.REV.read_text() if study.REV.exists() else ""
    if not o.list and (not rev.strip() or "dirty" in rev or "unsynced" in rev):
        raise SystemExit(f"REV {rev!r}: commit, then sync_remote.sh")
    jobs = []
    for var in o.variants.split(","):
        for cid in o.cells.split(","):
            st, name = cid.split("/")
            f = scaled(
                study.flags(*study.cells(st, "deployed", "off")[name]), *VARIANTS[var]
            )
            if f is None or o.list:
                print(
                    f"{var}/{cid}: {'not run, unchanged' if f is None else ' '.join(f)}"
                )
                continue
            d = o.root / var / cid
            d.mkdir(parents=True, exist_ok=True)
            for pin, text in ((d / "flags.txt", " ".join(f) + "\n"), (d / "REV", rev)):
                if pin.exists() and pin.read_text() != text:
                    raise SystemExit(f"{d}: {pin.name} changed since the first run")
                if not pin.exists() and any(d.glob("*.csv")):
                    raise SystemExit(f"{d}: results without {pin.name}")
                pin.write_text(text)
            jobs += [
                (d / f"{p}_s{s}.csv", [p, "--seed", str(s), *f])
                for p in o.plans.split(",")
                for s in range(o.seeds)
                if not (d / f"{p}_s{s}.csv").exists()
            ]
    if not jobs:
        return 0
    print(f"{len(jobs)} walls to run, {o.workers} workers", flush=True)
    with ThreadPoolExecutor(o.workers) as pool:
        done = list(pool.map(study.run_one, jobs))
    print(f"{sum(done)}/{len(done)} walls wrote a csv")
    return 0 if all(done) else 1


if __name__ == "__main__":
    sys.exit(main())
