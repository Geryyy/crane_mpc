#!/usr/bin/env python3
"""
Improvement studies on the placement sim (issue 363 step 8): 3 field wall plans x N seeds per cell.

    ./study.py A                       # all cells of study A, 20 seeds, 6 workers
    ./study.py C --cells absplace_tip_dep --seeds 1 --plans wall_2_1_d45 --workers 1   # smoke
    ./study.py C --best-act step_db0 --best-perc tip_ideal    # 'best of A/B' named explicitly
    ./study.py --list

Base = gate v5c (r363/cal5c.sh SEED0): the deployed cell of A, B and C is that run. A cell adds
or replaces flags. Results: <root>/<study>/<cell>/<plan>_s<seed>.{csv,log}; a csv present = done
(resumable), flags.txt and REV (sync_remote.sh) pin the cell's config and code, a mismatch stops
the run.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANS = ("wall_2_1_d45", "wall_2_1_rot90", "wall_2_1_store")
ROOT = Path.home() / "cbs_replay_1118" / "studies_v5"  # v4: studies_v4/, v3: studies_v3/
REV = Path.home() / "cbs_study" / "r363" / "REV"  # sync_remote.sh; absent: git describe here
WORLD = ["--perception", "perception", "--elastic", "elastic", "--grasp-yaw-mean", "-0.02",
         "--grasp-yaw-sd", "0.0265", "--grasp-shift-sd", "0", "--grasp-tilt-sd", "0.015",
         "--in-hand-bias", "1", "--jaw-occlusion"]
EMPIRICAL = ["--act-map", "--act-delay", "--act-stick"]  # boom, arm, telescope, rotator
CHAIN = ["--act-chain", "--chain-axes", "sw", "--chain-band", "--chain-hyst", "--chain-creep",
         "--act-params", '{"chain_creep": {"sw": [0.00029, 0.00047]}}']  # creep: all 12, hyst 1 / 7
CLOUD = ("noise", "sampling", "distortion", "merge")  # point-cloud sources, 'noise' below
OFF = CLOUD + ("angle_scale", "mount", "encoder_scale", "direction", "fk_chain")

ACT = {  # slew chain knobs; boom..rotator stay empirical
    "deployed": [],
    "step": ["--chain-psi-step", "1.0"],  # Psi re-matched to today's valve: step onto its edge
    "db05": ["--chain-deadband", "0.5"],  # better valve, deployed Psi: over-compensates
    "db0": ["--chain-deadband", "0"],
    "cmp05": ["--chain-compliance", "0.5"],  # less lost motion
    "cmp0": ["--chain-compliance", "0"],
    "step_db05": ["--chain-psi-step", "1.0", "--chain-deadband", "0.5"],  # Psi re-matched
    "step_db0": ["--chain-psi-step", "1.0", "--chain-deadband", "0"],  # no step, continuous
    "step_cmp0": ["--chain-psi-step", "1.0", "--chain-compliance", "0"],
    "step_db0_cmp0": [
        "--chain-psi-step", "1.0", "--chain-deadband", "0", "--chain-compliance", "0"],
    "psi1116": ["--chain-psi", "1116"],  # sanity: 11-16 c_s 46 / 35 mm
}
for k, s in (("075", "0.75"), ("125", "1.25"), ("15", "1.5")):  # edge drift, +q1 9 -> 15 11-16/18
    for d, pair in (("p", f"{s},1"), ("m", f"1,{s}")):  # one direction, +q1 / -q1
        ACT[f"db{k}{d}"] = ["--chain-deadband", pair]  # deployed Psi
        ACT[f"step_db{k}{d}"] = ["--chain-psi-step", "1.0", "--chain-deadband", pair]


def scales(**s):
    return [a for k, v in s.items() for a in ("--perception-scale", f"{k}={v}")]


PERC = {  # column mount unless named
    "deployed": [],
    "noise05": scales(**dict.fromkeys(CLOUD, 0.5)),
    "noise0": scales(**dict.fromkeys(CLOUD, 0)),
    "angle0": scales(angle_scale=0),
    "tip": ["--mount", "tip"],
    "tip_ideal": ["--mount", "tip", *scales(mount=0, fk_chain=0)],  # no frame / droop error
    "tip_nobias": ["--mount", "tip", "--in-hand-bias", "0"],  # sensitivity: tip sees no bias
    "tip_ideal_nobias": ["--mount", "tip", *scales(mount=0, fk_chain=0), "--in-hand-bias", "0"],
    "off": [*scales(**dict.fromkeys(OFF, 0)), "--in-hand-bias", "0"],  # truth: upper bound
}
MODE = {
    "rel": [],  # as deployed: lidar through FK, neighbours relative to the refined start block
    "abs": ["--plan-targets"],  # targets from the plan, in-air loop kept
    "absplace": ["--absolute-placement"],  # plan targets, FK + pickup grasp offset, no loop
    "scan": ["--measure", "relative"],  # one-scan relative: frame errors cancel
}


def cells(study, best_act, best_perc):
    """Cell name -> (actuation flags or None for plain C3, extra flags)."""
    if study == "A":
        return {k: (ACT[k], []) for k in ACT}
    if study == "B":
        return {k: (ACT["deployed"], PERC[k]) for k in PERC}
    if study == "C":
        return {
            f"{m}_{mount}_{a}": (ACT[act], MODE[m] + (["--mount", "tip"] if mount == "tip" else []))
            for m in MODE for mount in ("column", "tip")
            for a, act in (("dep", "deployed"), (best_act, best_act))
        }
    if study == "D":
        out = {
            f"{best_act}+{best_perc}": (ACT[best_act], PERC[best_perc]),
            "ideal": (None, PERC["off"]),
        }
        if f"{best_perc}_nobias" in PERC:
            out[f"{best_act}+{best_perc}_nobias"] = (ACT[best_act], PERC[f"{best_perc}_nobias"])
        return out
    raise SystemExit(f"unknown study {study}")


def flags(act, extra):
    return WORLD + ([] if act is None else CHAIN + EMPIRICAL + act) + extra


def run_one(job):
    out, args = job
    log = out.with_suffix(".log")
    with log.open("w") as f:
        code = subprocess.call([sys.executable, str(HERE / "run_wall.py"), *args,
                                "--out", str(out)], stdout=f, stderr=subprocess.STDOUT)
    print(f"{'ok ' if out.exists() else 'FAILED'} {out.parent.name}/{out.name} exit {code}",
          flush=True)
    return out.exists()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=("A", "B", "C", "D"))
    parser.add_argument("--cells", help="comma list; default all")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed0", type=int, default=0)
    parser.add_argument("--plans", default=",".join(PLANS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--best-act", default="step_db0_cmp0", choices=sorted(ACT))
    parser.add_argument("--best-perc", default="tip_ideal", choices=sorted(PERC))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--list", action="store_true", help="print cells and flags, run nothing")
    o = parser.parse_args(argv)
    studies = [o.study] if o.study else "ABCD"
    jobs = []
    rev = REV.read_text() if REV.exists() else subprocess.run(
        ["git", "-C", str(HERE), "describe", "--always", "--dirty"], capture_output=True,
        text=True).stdout
    if o.study and not o.list and (not rev.strip() or "dirty" in rev or "unsynced" in rev):
        raise SystemExit(f"REV {rev!r}: commit, then sync_remote.sh")
    for study in studies:
        table = cells(study, o.best_act, o.best_perc)
        names = o.cells.split(",") if o.cells else list(table)
        for name in names:
            if name not in table:
                raise SystemExit(f"{study}: no cell {name}; cells {list(table)}")
            cell_flags = flags(*table[name])
            if o.list or not o.study:
                print(f"{study}/{name}: {' '.join(cell_flags)}")
                continue
            d = o.root / study / name
            d.mkdir(parents=True, exist_ok=True)
            for pin, text in ((d / "flags.txt", " ".join(cell_flags) + "\n"), (d / "REV", rev)):
                if pin.exists() and pin.read_text() != text:
                    raise SystemExit(f"{d}: {pin.name} changed since the first run, move the cell "
                                     f"away\n  was {pin.read_text()}  now {text}")
                if not pin.exists() and any(d.glob("*.csv")):
                    raise SystemExit(f"{d}: results without {pin.name}, move the cell away")
                pin.write_text(text)
            for plan in o.plans.split(","):
                for seed in range(o.seed0, o.seed0 + o.seeds):
                    out = d / f"{plan}_s{seed}.csv"
                    if not out.exists():
                        jobs.append((out, [plan, "--seed", str(seed), *cell_flags]))
    if not jobs:
        return 0
    print(f"{len(jobs)} walls to run, {o.workers} workers", flush=True)
    with ThreadPoolExecutor(o.workers) as pool:
        done = list(pool.map(run_one, jobs))
    print(f"{sum(done)}/{len(done)} walls wrote a csv")
    return 0 if all(done) else 1


if __name__ == "__main__":
    sys.exit(main())
