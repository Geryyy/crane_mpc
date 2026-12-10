#!/usr/bin/env python3
"""
Improvement studies on the placement sim (issue 363 step 8): 3 field wall plans x N seeds per cell.

    ./study.py A                       # all cells of study A, 20 seeds, 6 workers
    ./study.py C --cells abs_tip_dep --seeds 1 --plans wall_2_1_d45 --workers 1   # smoke
    ./study.py C --best-act step_db0 --best-perc tip_ideal    # 'best of A/B' named explicitly
    ./study.py --list

Base = the gate's as-run config (gate/run.sh); a cell adds or replaces flags. Results:
<root>/<study>/<cell>/<plan>_s<seed>.{csv,log}; a csv present = done (resumable), flags.txt pins
the cell's config and a mismatch stops the run. `abs` cells take targets from the plan
(fallback_absolute_position) instead of the refined start block: run_wall has no flag for it,
so `study.py _wall` patches run_wall.targets.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANS = ("wall_2_1_d45", "wall_2_1_rot90", "wall_2_1_store")
ROOT = Path.home() / "cbs_replay_1118" / "studies"
WORLD = ["--perception", "perception", "--elastic", "elastic", "--grasp-yaw-sd", "0.030",
         "--grasp-shift-sd", "0.04", "--release-shift", "-0.013"]
EMPIRICAL = ["--act-map", "--act-delay", "--act-stick"]  # boom, arm, telescope, rotator
CHAIN = ["--act-chain", "--chain-axes", "sw", "--chain-band"]  # slew
CLOUD = ("noise", "sampling", "distortion", "merge")  # point-cloud sources, 'noise' below
OFF = CLOUD + ("angle_scale", "mount", "encoder_scale", "direction", "fk_chain")

ACT = {  # slew chain knobs; boom..rotator stay empirical
    "deployed": [],
    "step": ["--chain-psi-step", "1.0"],
    "db05": ["--chain-deadband", "0.5"],
    "db0": ["--chain-deadband", "0"],
    "cmp05": ["--chain-compliance", "0.5"],
    "cmp0": ["--chain-compliance", "0"],
    "step_db0": ["--chain-psi-step", "1.0", "--chain-deadband", "0"],
    "step_cmp0": ["--chain-psi-step", "1.0", "--chain-compliance", "0"],
    "step_db0_cmp0": [
        "--chain-psi-step", "1.0", "--chain-deadband", "0", "--chain-compliance", "0"],
    "psi1116": ["--chain-psi", "1116"],  # sanity: 11-16 c_s 46 / 35 mm
}


def scales(**s):
    return [a for k, v in s.items() for a in ("--perception-scale", f"{k}={v}")]


PERC = {  # column mount unless named
    "deployed": [],
    "noise05": scales(**dict.fromkeys(CLOUD, 0.5)),
    "noise0": scales(**dict.fromkeys(CLOUD, 0)),
    "angle0": scales(angle_scale=0),
    "tip": ["--mount", "tip"],
    "tip_ideal": ["--mount", "tip", *scales(mount=0, fk_chain=0)],  # no frame / droop error
    "off": scales(**dict.fromkeys(OFF, 0)),  # truth: upper bound
}
MODE = {
    "rel": [],  # as deployed: lidar through FK, neighbours relative to the refined start block
    "abs": ["--plan-targets"],  # targets from the plan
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
        return {
            f"{best_act}+{best_perc}": (ACT[best_act], PERC[best_perc]),
            "ideal": (None, PERC["off"]),
        }
    raise SystemExit(f"unknown study {study}")


def flags(act, extra):
    return WORLD + ([] if act is None else CHAIN + EMPIRICAL + act) + extra


def run_one(job):
    out, args = job
    log = out.with_suffix(".log")
    with log.open("w") as f:
        code = subprocess.call([sys.executable, str(HERE / "study.py"), "_wall", *args,
                                "--out", str(out)], stdout=f, stderr=subprocess.STDOUT)
    print(f"{'ok ' if out.exists() else 'FAILED'} {out.parent.name}/{out.name} exit {code}",
          flush=True)
    return out.exists()


def wall(argv):
    """run_wall with --plan-targets: every target from the plan, nothing relative."""
    sys.path.insert(0, str(HERE))
    import run_wall

    if "--plan-targets" in argv:
        argv = [a for a in argv if a != "--plan-targets"]
        relative = run_wall.targets

        def from_plan(item, previous, placed):
            if "absolute_position" not in item:
                item = {**item, "absolute_position": item["fallback_absolute_position"]}
            return relative(item, previous, placed)

        run_wall.targets = from_plan
    return run_wall.main(argv)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_wall"]:
        return wall(argv[1:])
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
            pin, text = d / "flags.txt", " ".join(cell_flags) + "\n"
            if pin.exists() and pin.read_text() != text:
                raise SystemExit(f"{d}: flags changed since the first run, move the cell away\n"
                                 f"  was {pin.read_text()}  now {text}")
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
