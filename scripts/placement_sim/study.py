#!/usr/bin/env python3
"""
Improvement studies on the placement sim (issue 363 step 8): 3 field wall plans x N seeds per cell.

Per model of the sub-models the gate does not pin down (slew hysteresis x jaw occlusion).

    ./study.py G --model h17_o1,h4_o0 --seeds 5          # both gates (11-18 fit, 11-16 test)
    ./study.py A --model h17_o1 --seed0 20               # lever set of A on fresh seeds
    ./study.py E --model h17_o1 --seed0 20               # A cells on the 11-16 config
    ./study.py C --cells absplace_tip_dep --seeds 1 --plans wall_2_1_d45 --workers 1   # smoke
    ./study.py S --cells deployed,LKACBG,Kel --seed0 20 --extra "--pickup-shift scan"   # sources
    ./study.py --list

Default cells: LEVERS (v6); any ACT / PERC / MODE cell by --cells. A cell adds or replaces flags.
Results: <root>/<model>/<study>/<cell>/<plan>_s<seed>.{csv,log}; a csv present = done (resumable),
flags.txt and REV (sync_remote.sh) pin the cell's config and code, a mismatch stops the run. The
sim is deterministic per seed (one random stream per source since v5b): a rerun of a seed repeats
it bit for bit, so fresh seeds, not reruns, give independent samples.
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANS = ("wall_2_1_d45", "wall_2_1_rot90", "wall_2_1_store")
PLANS_1116 = (
    "wall_2_1_rot90",
    "wall_2_1_store",
)  # wall_2_1 out: c0_b0 at r 7.26 m reads 0.105 m > the 0.10 load-off gate, bend model F
ROOT = (
    Path.home() / "cbs_replay_1118" / "studies_v6"
)  # v5: studies_v5 (gate v5c), v4: studies_v4
REV = (
    HERE.parents[5] / "REV"
)  # sync_remote.sh, beside the tree; absent: git describe here
WORLD = [
    "--perception",
    "perception",
    "--elastic",
    "elastic",
    "--grasp-yaw-mean",
    "-0.02",
    "--grasp-yaw-sd",
    "0.0265",
    "--grasp-shift-sd",
    "0",
    "--grasp-tilt-sd",
    "0.015",
    "--in-hand-bias",
    "1",
]
EMPIRICAL = ["--act-map", "--act-delay", "--act-stick"]  # boom, arm, telescope, rotator
CHAIN = [
    "--act-chain",
    "--chain-axes",
    "sw",
    "--chain-band",
    "--chain-hyst",
    "--chain-creep",
]
HYST = {
    "h4": (4, 4),
    "h17": (1, 7),
    "h8": (8, 8),
}  # sp +q1, -q1: gate v5 4 / 8, v5c 1 / 7
CREEP = {
    "h4": (0.19, 0.23),
    "h17": (0.20, 0.22),
    "h8": (0.19, 0.25),
}  # mrad/s, creep_fit.py
MODELS = {f"{h}_o{o}": (h, o) for h in HYST for o in (1, 0)}  # o: jaw occlusion
DAY_1116 = [
    "--day",
    "1116",
    "--chain-psi",
    "1116",
    "--chain-deadband",
    "0.63,0.56",
]  # edges +9.2 / 14.5, -7.2 / 12.9 sp, H_static.csv 11-16
CLOUD = (
    "noise",
    "sampling",
    "distortion",
    "merge",
)  # point-cloud sources, 'noise' below
OFF = CLOUD + ("angle_scale", "mount", "encoder_scale", "direction", "fk_chain")

ACT = {  # slew chain knobs; boom..rotator stay empirical
    "deployed": [],
    "step": [
        "--chain-psi-step",
        "1.0",
    ],  # Psi re-matched to today's valve: step onto its edge
    "db05": ["--chain-deadband", "0.5"],  # better valve, deployed Psi: over-compensates
    "db0": ["--chain-deadband", "0"],
    "cmp05": ["--chain-compliance", "0.5"],  # less lost motion
    "cmp0": ["--chain-compliance", "0"],
    "step_db05": [
        "--chain-psi-step",
        "1.0",
        "--chain-deadband",
        "0.5",
    ],  # Psi re-matched
    "step_db0": [
        "--chain-psi-step",
        "1.0",
        "--chain-deadband",
        "0",
    ],  # no step, continuous
    "step_cmp0": ["--chain-psi-step", "1.0", "--chain-compliance", "0"],
    "step_db0_cmp0": [
        "--chain-psi-step",
        "1.0",
        "--chain-deadband",
        "0",
        "--chain-compliance",
        "0",
    ],
    "psi1116": ["--chain-psi", "1116"],  # sanity: 11-16 c_s 46 / 35 mm
    "creep0": ["--chain-creep", "0"],  # injected source off
}
for k, s in (
    ("075", "0.75"),
    ("125", "1.25"),
    ("15", "1.5"),
):  # edge drift, +q1 9 -> 15 11-16/18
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
    "bias0": ["--in-hand-bias", "0"],  # injected source off
    "tip": ["--mount", "tip"],
    "tip_ideal": [
        "--mount",
        "tip",
        *scales(mount=0, fk_chain=0),
    ],  # no frame / droop error
    "tip_nobias": [
        "--mount",
        "tip",
        "--in-hand-bias",
        "0",
    ],  # sensitivity: tip sees no bias
    "tip_ideal_nobias": [
        "--mount",
        "tip",
        *scales(mount=0, fk_chain=0),
        "--in-hand-bias",
        "0",
    ],
    "off": [
        *scales(**dict.fromkeys(OFF, 0)),
        "--in-hand-bias",
        "0",
    ],  # truth: upper bound
}
MODE = {
    "rel": [],  # as deployed: lidar through FK, neighbours relative to the refined start block
    "abs": ["--plan-targets"],  # targets from the plan, in-air loop kept
    "absplace": [
        "--absolute-placement"
    ],  # plan targets, FK + pickup grasp offset, no loop
    "scan": ["--measure", "relative"],  # one-scan relative: frame errors cancel
}
SOURCES = {  # source group -> parts -> flags that idealise it
    "L": {"cloud": PERC["noise0"], "cal": scales(angle_scale=0, mount=0)},  # lidar
    "K": {
        "enc": scales(encoder_scale=0, direction=0),  # slew encoder scale, backlash
        "el": [*scales(fk_chain=0), "--elastic", "elastic_stub"],  # rigid FK true, tip zero, hang
        "gain": ["--elastic-scale", "gain=0"],  # elastic terms alone, no-op under the stub
        "self": ["--elastic-scale", "self_weight=0"],
        "load": ["--elastic-scale", "payload=0"],
    },  # kinematics, elasticity
    "A": {"sw": [], "ax": []},  # slew chain, boom..rotator maps -> C3 as fitted, by flags()
    "C": {"": ACT["creep0"]},  # creep, kept on C3
    "B": {"": PERC["bias0"]},  # in-hand bias
    "G": {
        "yaw": ["--grasp-yaw-mean", "0", "--grasp-yaw-sd", "0"],
        "tilt": ["--grasp-tilt-sd", "0"],
    },  # grasp yaw, tilt
}
TILT = ["--truck-roll", "-0.0201", "--truck-pitch", "0.0002"]  # 18 Nov, truck_pitch.txt
VALVE = ["--chain-step-flow", *ACT["creep0"]]  # slew creep from the valve, injection off
MECH = [*VALVE, "--act-descent", *TILT]
MECH_1116 = [*VALVE, "--act-descent", "--truck-roll", "-0.0173", "--truck-pitch", "-0.0158",
             "--release-along", "0.019"]  # nothing fitted on 11-16; its deadband edges left out
TUNED = {  # attribution/tune_act, fitted on 11-18 open-loop replays only
    "chain_hyst_top": {"sw": 20.0},  # hysteresis seen in the step region only
    "chain_dead_open": ["sw"],  # starts late, stops on time
    "chain_dead_time_s": {"sw": 0.05},
    "chain_lag_s": {"sw": 0.20},
    "descent": {  # plateau 6.8 mrad/s below 9.5; dfit.py
        "crawl": 0.0095, "slope": 0.0, "offset": 0.0068, "fade": 0.0016, "lag_s": 0.12,
        "speed": (0.0095, 0.010, 0.020, 0.0325, 0.05, 0.075, 0.11),
        "gain": (0.716, 1.285, 1.014, 1.225, 1.004, 0.945, 1.10),
    },
    "map_edge": {"ka": (0.0022, None)},  # arm out: crane 0 below 2.2 mrad/s
    "sa+": (
        (
            0.0, 5.3285, 8.3266, 10.848, 12.219, 17.459, 23.015, 46.03, 69.045, 92.06, 125.44,
            229.13, 271.75, 552.36
        ),
        (
            0.0, 0.0, 11.04, 17.387, 18.847, 22.837, 23.603, 38.023, 49.445, 56.163, 60.946, 89.127,
            108.36, 239.82
        ),
    ),
    "sa-": (
        (
            0.0, 1.775, 2.4948, 4.4798, 8.6642, 12.754, 18.823, 26.558, 39.183, 61.755, 81.18,
            108.24, 183.57, 324.72, 541.2
        ),
        (
            0.0, 0.0878, 14.943, 26.142, 35.212, 43.315, 50.159, 58.193, 79.792, 100.66, 112.0,
            129.14, 168.97, 214.75, 317.71
        ),
    ),
}
H18 = {  # slew H from 11-18 windows, campaign in the bins 11-18 lacks; h18.py
    "sw+": (
        (
            0.0, 13.747, 17.562, 21.846, 27.872, 46.428, 68.972, 76.394, 136.99, 211.61, 274.08,
            592.79
        ),
        (
            0.0, 1.3109, 4.0195, 10.774, 15.337, 33.839, 60.641, 69.465, 113.71, 177.74, 238.89,
            498.82
        ),
    ),
    "sw-": (
        (
            0.0, 6.9319, 7.3486, 9.7526, 12.447, 16.499, 25.0, 31.078, 39.596, 55.737, 85.949,
            118.74, 182.86, 327.75, 597.13
        ),
        (
            0.0, 0.0018, 0.2296, 0.3806, 0.6405, 9.8735, 20.713, 31.977, 36.585, 49.75, 78.766,
            98.131, 161.77, 287.81, 526.65
        ),
    ),
}
TUNE = ["--chain-axes", "sw,sa", "--boom-i", "0.05"]  # telescope on the chain: the day's Psi, H18
ADDED = {  # S cells that add a source to deployed
    "tilt": TILT,
    "hold18": ["--release-along", "0.018"],  # field mean pitch 0.930 m, sim 0.912
    "hold30": ["--release-along", "0.030"],  # field max pitch 0.942 m (run2)
    "mcreep": VALVE,
    "mdesc": ["--act-descent"],
    "mech0": MECH,  # every mechanism, no hold-off
    "mech": [*MECH, "--release-along", "0.019"],  # digital-twin candidate; hold-off as calibrated
    "mech_psi1116": [*MECH, "--chain-psi", "1116"],  # no Psi step: no creep
    "mech1116T": [*MECH_1116, *DAY_1116[:4]],  # transfer day on the 11-18 lidar TF
    "mech1116": [*MECH_1116, "--lidar-tf-nominal", *DAY_1116[:4]],  # transfer: 11-16 Psi, tilt, TF
    "mech1116e": [*ACT["creep0"], *MECH_1116[3:], "--lidar-tf-nominal", *DAY_1116],  # + 11-16 valve edges
    "mech_bi": [*MECH, "--release-along", "0.019", "--boom-i", "0.05"],  # boom i as on the crane
    "tuned": [*MECH, "--release-along", "0.019", *TUNE, "--act-params", json.dumps(TUNED)],
    "tuned18": [*MECH, "--release-along", "0.019", *TUNE,
                "--act-params", json.dumps({**TUNED, **H18})],
    "tuned1116": [*MECH_1116, "--lidar-tf-nominal", *DAY_1116[:4], *TUNE,
                  "--act-params", json.dumps({**TUNED, **H18})],  # held out: nothing fitted on 11-16
}
DROP = {  # tuned18 less one change (tune_act ablation); less H18 is the cell tuned
    "a_top": ("chain_hyst_top",),
    "a_open": ("chain_dead_open", "chain_dead_time_s", "chain_lag_s"),
    "a_desc": ("descent",),
    "a_arm": ("map_edge",),
    "a_tele": ("sa+", "sa-"),
}
for _k, _keys in DROP.items():
    _axes = "sw" if _k == "a_tele" else "sw,sa"
    ADDED[_k] = [*MECH, "--release-along", "0.019", "--chain-axes", _axes, "--boom-i", "0.05",
                 "--act-params",
                 json.dumps({a: v for a, v in {**TUNED, **H18}.items() if a not in _keys})]
ADDED["a_bi"] = [*MECH, "--release-along", "0.019", "--chain-axes", "sw,sa",
                 "--act-params", json.dumps({**TUNED, **H18})]
FIT18 = json.loads((Path(__file__).parent / "fit_actuation_1118_result.json").read_text())["spec"]
_FIT = ["--chain-axes", FIT18["axes"], "--boom-i", "0.05", "--act-params", json.dumps(FIT18["act"])]
ADDED["tuned18n"] = [*MECH, "--release-along", "0.019", *_FIT]  # 18 Nov closed-loop replay fit
ADDED["tuned1116n"] = [*MECH_1116, "--lidar-tf-nominal", *DAY_1116[:4], *_FIT]  # 16 Nov: seen
_CO = json.loads((Path(__file__).parent / "fit_actuation_1118_result.json").read_text())["CO"]
_CO = _CO["spec"]
ADDED["co18"] = [*MECH, "--release-along", "0.019", "--chain-axes", _CO["axes"], "--boom-i", "0.05",
                 "--act-params", json.dumps(_CO["act"])]  # CO, failed A1: report only
_SVF = json.loads((Path(__file__).parent / "slew_valve_flow_result.json").read_text())["variants"]
for _k, _v in _SVF.items():  # slew valve flow (slew_valve_flow.json): Q for H, oil compliance, no relaxation
    ADDED[_k] = [*MECH, "--release-along", "0.019", "--act-params", json.dumps(_v)]
_SBL = json.loads((Path(__file__).parent / "slew_band_load_result.json").read_text())["variants"]
for _k, _v in _SBL.items():  # S1 with the slew band by boom p_A (slew_band_load.json, post hoc)
    ADDED[_k] = [*MECH, "--release-along", "0.019", "--act-params", json.dumps(_v)]
_SRG = json.loads((Path(__file__).parent / "slew_ring_result.json").read_text())["variants"]
for _k in ("slewq_ring", "slewq_ring_c3k"):  # S3: slewing-ring friction by boom force (slew_ring.json)
    _v = _SRG[_k]
    ADDED[_k] = [*MECH, "--release-along", "0.019", *_v["flags"],
                 "--act-params", json.dumps(_v["act_params"])]
for _k in ("mech", "tuned18n", "slewq", "slewq_ring"):  # release_seq.json: field load-off order
    ADDED[f"{_k}_rs"] = [*ADDED[_k], "--release-seq"]
for _n, _t in (("short", "0.04 1.76 2.32 5.88 8.35"), ("long", "0.04 5.03 5.59 9.15 11.62"),
               ("jaw", "0.04 2.93 3.16 7.05 9.52")):
    ADDED[f"slewq_rs_{_n}"] = [*ADDED["slewq"], "--release-seq", *_t.split()]  # report only
for _k in ("tuned18", "a_bi"):  # diagnosis: boom integral gain x step-flow creep
    ADDED[f"dg_{_k}_sf0"] = [x for x in ADDED[_k] if x != "--chain-step-flow"]
LEVERS = {  # v6 default cells
    "G": ["g1118", "g1116"],
    "A": ["deployed", "cmp0", "step_cmp0", "db05", "db15p", "db15m", "creep0"],
    "B": ["off", "noise0", "bias0"],
    "C": ["absplace_column_dep", "rel_tip_dep", "scan_tip_dep", "absplace_tip_dep"],
    "D": ["ideal"],
    "E": ["deployed", "cmp0"],  # A levers on the 11-16 day (slew stop dominant)
    "S": ["deployed", "LKACBG", *"LKACBG", *("LKACBG".replace(g, "") for g in "LKACBG"),
          "Lcloud", "Lcal", "Kenc", "Kel", "Asw", "Aax", "Gyaw", "Gtilt"],  # S1 screen
}


def source_cell(name):
    """S cell 'deployed' or the groups / parts idealised, in SOURCES order: LK, LcalKel, LKACBG."""
    tokens = re.findall(r"([LKACBG])([a-z]*)", name) if name != "deployed" else []
    order = [(g, p) for g in SOURCES for p in ("", *SOURCES[g])]
    idx = [order.index(t) if t in order else -1 for t in tokens]
    spelled = name == "deployed" or "".join(g + p for g, p in tokens) == name
    whole_and_part = any((g, "") in tokens for g, p in tokens if p)
    if not spelled or -1 in idx or idx != sorted(set(idx)) or whole_and_part:
        return None
    ideal = {(g, q) for g, p in tokens for q in SOURCES[g] if p in ("", q)}
    extra = [f for g, parts in SOURCES.items() for q, fl in parts.items() if (g, q) in ideal
             for f in fl]
    return [], extra, ("A", "sw") not in ideal, ("A", "ax") not in ideal


def cells(study):
    """Cell name -> (actuation flags or None for plain C3, extra flags[, slew, axes as flags()])."""
    if study == "G":
        return {"g1118": (ACT["deployed"], []), "g1116": (ACT["deployed"], DAY_1116)}
    if study == "A":
        return {k: (ACT[k], []) for k in ACT}
    if study == "B":
        return {k: (ACT["deployed"], PERC[k]) for k in PERC}
    if study == "C":
        return {
            f"{m}_{mount}_dep": (
                ACT["deployed"],
                MODE[m] + (["--mount", "tip"] if mount == "tip" else []),
            )
            for m in MODE
            for mount in ("column", "tip")
        }
    if study == "E":
        return {k: (ACT[k], DAY_1116) for k in ACT}
    if study == "D":
        return {"ideal": (None, PERC["off"]), "act_ideal": (None, [])}  # act_ideal: C3 only, perception kept
    if study == "S":  # any source_cell name runs, main() parses it
        return {n: source_cell(n) for n in LEVERS["S"]} | {k: ([], v) for k, v in ADDED.items()}
    raise SystemExit(f"unknown study {study}")


def flags(model, act, extra, slew=True, axes=True):
    """Cell flags; slew / axes False: slew chain / boom..rotator maps off, C3 as fitted there."""
    h, occlusion = MODELS[model]
    world = WORLD + (["--jaw-occlusion"] if occlusion else [])
    params = {
        "chain_creep": {"sw": [1e-3 * x for x in CREEP[h]]},
        "chain_hyst": {"sw": HYST[h]},
    }
    if act is not None and "--act-params" in extra:  # one --act-params: the cell's merged in
        i = extra.index("--act-params")
        params.update(json.loads(extra[i + 1]))
        extra = extra[:i] + extra[i + 2:]
    chain = (CHAIN if slew else ["--chain-creep"]) + ["--act-params", json.dumps(params)]
    chain += (EMPIRICAL + ([] if slew else ["--act-axes", "ha,ka,sa,ro"])) if axes else []
    return world + ([] if act is None else chain + act) + extra


def run_one(job):
    out, args = job
    log = out.with_suffix(".log")
    with log.open("w") as f:
        code = subprocess.call(
            [sys.executable, str(HERE / "run_wall.py"), *args, "--out", str(out)],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    print(
        f"{'ok ' if out.exists() else 'FAILED'} {out.parent.name}/{out.name} exit {code}",
        flush=True,
    )
    return out.exists()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("study", nargs="?", choices=tuple(LEVERS))
    parser.add_argument(
        "--model", default="h17_o1", help=f"comma list of {list(MODELS)}"
    )
    parser.add_argument("--cells", help="comma list; default LEVERS")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed0", type=int, default=0)
    parser.add_argument(
        "--plans", help=f"default {','.join(PLANS)}; 11-16 cells {','.join(PLANS_1116)}"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--extra", default="", help="flags added to every cell")
    parser.add_argument(
        "--list", action="store_true", help="print cells and flags, run nothing"
    )
    o = parser.parse_args(argv)
    studies = [o.study] if o.study else list(LEVERS)
    jobs = []
    rev = (
        REV.read_text()
        if REV.exists()
        else subprocess.run(
            ["git", "-C", str(HERE), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
        ).stdout
    )
    if (
        o.study
        and not o.list
        and (not rev.strip() or "dirty" in rev or "unsynced" in rev)
    ):
        raise SystemExit(f"REV {rev!r}: commit, then sync_remote.sh")
    for model in o.model.split(","):
        for study in studies:
            table = cells(study)
            for name in o.cells.split(",") if o.cells else LEVERS[study]:
                if study == "S" and name not in table and source_cell(name):
                    table[name] = source_cell(name)
                if name not in table:
                    raise SystemExit(f"{study}: no cell {name}; cells {list(table)}")
                cell_flags = flags(model, *table[name]) + o.extra.split()
                if o.list or not o.study:
                    print(f"{model}/{study}/{name}: {' '.join(cell_flags)}")
                    continue
                d = o.root / model / study / name
                d.mkdir(parents=True, exist_ok=True)
                for pin, text in (
                    (d / "flags.txt", " ".join(cell_flags) + "\n"),
                    (d / "REV", rev),
                ):
                    if pin.exists() and pin.read_text() != text:
                        raise SystemExit(
                            f"{d}: {pin.name} changed since the first run, move the "
                            f"cell away\n  was {pin.read_text()}  now {text}"
                        )
                    if not pin.exists() and any(d.glob("*.csv")):
                        raise SystemExit(
                            f"{d}: results without {pin.name}, move the cell away"
                        )
                    pin.write_text(text)
                day_plans = PLANS_1116 if "--day" in cell_flags else PLANS
                plans = o.plans.split(",") if o.plans else day_plans
                for seed in range(
                    o.seed0, o.seed0 + o.seeds
                ):  # whole seed triplets first
                    for plan in plans:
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
