#!/usr/bin/env python3
"""
One 11-18 wall plan in closed loop on the placement sim (issue 363 step 1).

    ./run_wall.py wall_2_1_rot90 [--seed S] [--out run.csv] [plant flags: replay.py's]
    ./run_wall.py wall_2_1_store --act-map --act-delay --act-stick

Each block starts in the jaws at its recorded 11-18 transfer start (`--segments`), hanging at
rest; course start at plan coordinates, neighbour and bridge relative to the refined pose of
c0_b0 (wall_plan_server). One csv row per placement: the field budget's terms measured and
true (`sequence.budget`), counts and phase times. `--perception`/`--elastic` name the modules;
`--perception-scale` reaches perception.configure.
"""

import argparse
import contextlib
import csv
import importlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wire_chain"))

import actuation  # noqa: E402
import changes  # noqa: E402
import harness  # noqa: E402
import mpc  # noqa: E402
import passive  # noqa: E402
import replay  # noqa: E402
import springs  # noqa: E402
import world as W  # noqa: E402
from moves import Moves  # noqa: E402
from sequence import IN_HAND_SD, WITHIN, Sequence, budget, release_seq  # noqa: E402

PLANS = (
    harness.PACKAGE.parent
    / "concrete_block_assembly_planning"
    / "config"
    / "wall_plans.yaml"
)
RUNS = {
    "wall_2_1_d45": "run2",
    "wall_2_1_rot90": "run3",
    "wall_2_1_store": "run5",
}  # 11-18 bags
RUNS_1116 = {
    "wall_2_1": "run1",
    "wall_2_1_rot90": {
        "c0_b0": "run6",
        "c0_b1": "run6",
        "c1_b0": "run4",
    },  # run4 built at y -1
    "wall_2_1_store": "run8",
}  # 11-16 bags, segments_1116.py
APPROACH_LATERAL = 0.30 * np.tan(
    np.radians(18.0)
)  # m, wall_plan_server: height x tan(angle)
APPROACH_Z = 3.841  # m world, wall_plan_server place_a2b_approach_z_m
TILT_1116 = np.array([0.0184, -0.0175])  # rad, K0 xy shift per m: 11-16 grip requests a -> b


def approach_k0(A_w, T_w, day):
    """Approach xy in K0; 11-16 tree: taken at APPROACH_Z in the tilted K0, a 7-9 cm leg."""
    A = W.to_k0(A_w)
    return A + TILT_1116 * (APPROACH_Z - T_w[2]) if day == "1116" else A


LEVERS = ("slew-ideal", "boom-true", "reading-exact", "slew-trim", "slew-shut", "boom-imu")


def arguments(argv):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--perception", default="perception_stub")
    pre.add_argument("--elastic", default="elastic_stub")
    known, _ = pre.parse_known_args(argv)
    modules = (
        importlib.import_module(known.perception),
        importlib.import_module(known.elastic),
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("plan", choices=sorted(RUNS | RUNS_1116))
    parser.add_argument(
        "--day",
        choices=("1118", "1116"),
        default="1118",
        help="transfer starts and tree of this lab day (1116: tilt leg, no re-fly)",
    )
    parser.add_argument("--perception", default="perception_stub", help="module")
    parser.add_argument("--elastic", default="elastic_stub", help="module")
    parser.add_argument(
        "--mount", choices=("column", "tip"), default="column", help="lidar"
    )
    parser.add_argument(
        "--measure",
        choices=("absolute", "relative"),
        default="absolute",
        help="absolute as on 11-18; relative: one scan with the target's reference block",
    )
    parser.add_argument(
        "--perception-scale",
        action="append",
        default=[],
        metavar="SOURCE=S",
        help="perception.configure scales, e.g. noise=0.5",
    )
    parser.add_argument(
        "--lidar-tf-nominal", action="store_true", help="column lidar on the 11-16 TF"
    )
    parser.add_argument(
        "--detector",
        type=Path,
        metavar="DIR",
        help="the crane's block detector reads the simulated scan: folder with its core (_core*.so) and "
        "detector.yaml; needs --detector-clutter, --jaw-occlusion, --crane-settings",
    )
    parser.add_argument(
        "--detector-clutter", type=Path, help="csv, returns measured at the jaws (detector.Clutter)"
    )
    parser.add_argument(
        "--detector-set",
        action="append",
        default=[],
        metavar="NAME=V",
        help="a value of the detector other than in its yaml, e.g. refine_huber_scale=0.01, "
        "filter.inner_clearance_m=0.08",
    )
    parser.add_argument(
        "--lidar-true",
        choices=("setS",),
        help="column lidar: true mount = calibration set S (with the angle scale), believed set T as "
        "before; replaces the shift perception.COLUMN_OFFSET",
    )
    parser.add_argument(
        "--elastic-scale",
        action="append",
        default=[],
        metavar="TERM=S",
        help="elastic.configure scales: gain, self_weight, payload",
    )
    parser.add_argument("--out", type=Path, help="csv; default <plan>_s<seed>.csv")
    parser.add_argument(
        "--segments",
        type=Path,
        help="transfer start npz; default ~/cbs_replay_<day>",
    )
    parser.add_argument(
        "--no-studs",
        dest="studs",
        action="store_false",
        help="plain boxes, as the Gazebo model",
    )
    parser.add_argument("--slow-down", type=float, default=1.0, help="BT run pace")
    parser.add_argument(
        "--grasp-yaw-sd", type=float, default=0.0, help="rad, block yaw in hand"
    )
    parser.add_argument(
        "--grasp-yaw-mean", type=float, default=0.0, help="rad, block yaw in hand"
    )
    parser.add_argument(
        "--grasp-shift-sd", type=float, default=0.0, help="m, block xy in hand"
    )
    parser.add_argument(
        "--grasp-tilt-sd",
        type=float,
        default=0.0,
        help="rad, block tilt in hand about the jaw axis",
    )
    parser.add_argument(
        "--release-shift",
        type=float,
        default=0.0,
        help="m along the jaw axis when the jaws open",
    )
    parser.add_argument(
        "--release-along",
        type=float,
        default=0.0,
        help="m off the face a neighbour was set against, as the jaws open (contact hold-off)",
    )
    parser.add_argument(
        "--release-seq",
        type=float,
        nargs="*",
        default=None,
        metavar="S",
        help="load-off -> lift in the field's order: controller off with the jaws shut, gripper "
        "move holding station, controller on for the lift; sequence.RELEASE_SEQ or five times",
    )
    parser.add_argument(
        "--release-ramp",
        type=float,
        nargs=2,
        default=None,
        metavar=("A", "B"),
        help="s from --release-seq free: block free at A, its hold on the crane fading to 0 at B",
    )
    parser.add_argument(
        "--hold-k-scale",
        type=float,
        nargs=5,
        default=None,
        metavar="S",
        help="C3 k x S per planned axis from --release-seq off to lift (the crane holds station)",
    )
    parser.add_argument(
        "--in-air-exit",
        type=float,
        default=WITHIN,
        help="m, in-air loop exit radius",
    )
    parser.add_argument(
        "--truck-roll",
        type=float,
        default=0.0,
        help="rad, static truck_roll: gravity in K0 (passive.gravity); 0 level",
    )
    parser.add_argument("--truck-pitch", type=float, default=0.0, help="rad, static truck_pitch")
    parser.add_argument(
        "--in-hand-bias",
        type=float,
        nargs="+",
        default=[0.0],
        help="scale of the per-grasp lidar bias of the block in the jaws (sequence.IN_HAND_SD); "
        "two values: radial, tangential",
    )
    parser.add_argument(
        "--jaw-occlusion",
        action="store_true",
        help="the gripper's meshes stop lidar rays while a block is in the jaws",
    )
    parser.add_argument(
        "--plan-targets", action="store_true", help="every target from the plan"
    )
    parser.add_argument(
        "--pickup-shift",
        choices=("motion", "scan", "mixed"),
        help="field pickup -> first in-air pass offset change (sequence.PICKUP_SHIFT_*): "
        "the block moves in the jaws, the pickup reading is biased, or radial misread and "
        "tangential motion",
    )
    parser.add_argument(
        "--absolute-placement",
        action="store_true",
        help="plan targets, no in-air loop: FK + pickup grasp offset (radial/tangential)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="<out>.npz: per slot the log (world.LOG, float32) from the end of entry b on, "
        "and t_stroke, t_lo, t_release, target, along",
    )
    parser.add_argument(
        "--grasp-com",
        type=Path,
        help="json {plan: {slot: [x, y]}}: the block's centre of mass off the jaw centre, m in the "
        "mount frame (mass only; the planner keeps the centred load)",
    )
    parser.add_argument(
        "--in-hand-offset",
        type=Path,
        help="json, m: the block sits off the jaw centre, geometry and mass; normal draws in the mount "
        "frame (mean, wall_sd, grasp_sd); bias_sd (radial, tangential) replaces --in-hand-bias",
    )
    parser.add_argument(
        "--idle-off",
        action="store_true",
        help="controller off between moves (settle waits, measurements), as the crane's tree; "
        "waypoint descents: after its PI recovery hold",
    )
    parser.add_argument(
        "--crane-settings",
        action="store_true",
        help="settings and order of 18 Nov: boom integral gain 0.05, pace of the corrections per plan, one scan "
        "then joints, frozen offset in the level entry, 1.5 m lifts (empty in 5 s), planner told the load read at "
        "the pickup, goal and settle waits, approval waits, one retry; needs --idle-off --release-seq",
    )
    parser.add_argument(
        "--grip-ik",
        choices=("seed", "deployed"),
        default="seed",
        help="free grip solves: telescope at the seed's, or picked by the deployed grip server's IK",
    )
    parser.add_argument(
        "--boom-play",
        type=float,
        metavar="RAD",
        help="the boom turns this far before its encoder follows (18 Nov: 0.012); needs --elastic-joints",
    )
    parser.add_argument(
        "--statics",
        type=Path,
        help="json, statics of 18 Nov (statics_1118.json) in place of elastic.py's: boom play with its share and "
        "start, boom gain error and zero, tip zero, depth in the jaws by pickup reach, slip, lidar and height gate "
        "in the truck's frame, lidar height error in the jaws; needs --elastic elastic --elastic-joints",
    )
    parser.add_argument(
        "--feedback-noise",
        type=Path,
        metavar="JSON",
        help="encoder and gyro noise, steps and refresh of the driven joints as the controller gets them, "
        "through the hardware's filter (feedback_noise_1118.json); the plant is not touched",
    )
    parser.add_argument(
        "--feedback-smooth",
        action="store_true",
        help="telescope read through the hardware's 0.35 s filter",
    )
    parser.add_argument(
        "--tree-heights",
        type=Path,
        metavar="JSON",
        help="heights as on 18 Nov (heights_1118.json): first block's target under where it comes to rest, later "
        "ones copied level over a sloping yard; detector reads high, so blocks hang and rest that much lower than "
        "--statics, fitted on its readings, has them; added to every reading unless --detector does it itself",
    )
    parser.add_argument(
        "--grasp-depth",
        type=Path,
        metavar="JSON",
        help="depth of the block in the jaws less the law of --statics as measured for each 18 Nov grasp, "
        "in place of its drawn scatter (depth_1118.json)",
    )
    parser.add_argument(
        "--lidar-height-once",
        action="store_true",
        help="the drawn day's lidar height error (line over reach) taken off: --statics was fitted with the "
        "crane's lidar as truth and holds that day's already",
    )
    parser.add_argument(
        "--lidar-map",
        type=Path,
        metavar="NPZ",
        help="column lidar's measured angle map (one redraw per seed) with its slew scale and residual, in "
        "place of the angle scale and the drawn distortion; needs --lidar-true setS",
    )
    parser.add_argument(
        "--clutter-by-view",
        action="store_true",
        help="--detector: clutter from the recorded scans closest in view at each reading; off: at the pickup, kept",
    )
    parser.add_argument(
        "--stud-friction",
        type=float,
        metavar="MU",
        help="friction of the blocks' studs in the recesses (default: as the faces); caught at a flank a block stays",
    )
    parser.add_argument(
        "--encoder-step",
        type=float,
        metavar="RAD",
        help="slew encoder behind the column by this between left and right moves (18 Nov 0.62e-3); "
        "off: 0.75e-3 ahead each way",
    )
    parser.add_argument(
        "--gate-as-field",
        type=Path,
        metavar="JSON",
        help="for the error terms: a stroke stopped too high goes on to the release where the crane went on "
        "on 18 Nov (gate_field_1118.json: stroke at which it let go, per slot); gate's verdicts in the csv",
    )
    parser.add_argument(
        "--lever",
        nargs="+",
        default=[],
        choices=LEVERS,
        help="study of what an error is worth. Ideal: slew-ideal (column on its reference from the first in-air "
        "descent to first contact), boom-true (software has the boom's true pitch for its encoder), reading-exact "
        "(lidar reads the true block). Real: slew-trim (slew brought within 1 mrad of its goal before the stroke), "
        "slew-shut (no slew command in the stroke), boom-imu (boom-true with the link IMUs' error)",
    )
    parser.add_argument("--second-pitch", type=float, metavar="M", help="second block aimed at this distance from the first (plans: 0.89); f_seat_* stay against the plan's")
    parser.add_argument("--transfer-log", action="store_true", help="<out>_transfer.json, .npz: every loaded transfer (mpc.transfers)")
    changes.add_arguments(parser)
    harness.add_arguments(parser)
    actuation.add_arguments(parser)
    passive.add_arguments(parser)
    springs.add_arguments(parser)
    parser.set_defaults(payload_mass=None, payload_com=None)
    options = parser.parse_args(argv)
    rs = options.release_seq
    if rs and (
        len(rs) != 5 or not np.all(np.isfinite(rs)) or rs[0] < 0.0 or np.any(np.diff(rs) <= 0.0)
    ):
        raise SystemExit("--release-seq: none or five increasing finite times >= 0, off .. lift")
    ramp, seq = options.release_ramp, release_seq(options)
    if ramp is not None and (
        seq is None
        or not np.all(np.isfinite(ramp))
        or not seq["act"] - seq["free"] < ramp[0] < ramp[1] < seq["end"] - seq["free"]
    ):
        raise SystemExit("--release-ramp: needs --release-seq, act - free < A < B < end - free")
    stiff = options.hold_k_scale
    if stiff is not None and (seq is None or not np.all(np.isfinite(stiff)) or min(stiff) <= 0.0):
        raise SystemExit("--hold-k-scale: needs --release-seq, five finite scales > 0")
    if options.boom_play is not None and not (options.elastic_joints and options.boom_play > 0.0):
        raise SystemExit("--boom-play: > 0 rad, with --elastic-joints")
    if options.statics is not None:
        s = options.statics = json.loads(options.statics.read_text())
        if options.elastic != "elastic" or not options.elastic_joints:
            raise SystemExit("--statics: needs --elastic elastic --elastic-joints")
        if options.boom_play is not None or options.elastic_scale or options.pickup_shift in ("motion", "mixed"):
            raise SystemExit("--statics: play, boom error and block position are measured; not with --boom-play, --elastic-scale, --pickup-shift motion | mixed")
        if options.mount != "column" or options.measure != "absolute":
            raise SystemExit("--statics: needs --mount column --measure absolute")  # perception's tip chain has its own boom error
        if "told_less_true_m" in s and (options.pickup_shift or not options.crane_settings):
            raise SystemExit("--statics: told_less_true_m needs --crane-settings and replaces --pickup-shift")
        if options.day != "1118" or options.plan not in s["pickup_reach_m"]:
            raise SystemExit("--statics: 18 Nov plans only")
        if (s["lidar_frame"], s["K_BOOM_scale"], s["TELE_scale"]) != ("truck", 1.0, 1.0):
            raise SystemExit("--statics: lidar_frame truck and spring scales 1 only")
    if options.lidar_map is not None and (options.lidar_true != "setS" or options.mount != "column"):
        raise SystemExit("--lidar-map: needs --lidar-true setS, column lidar")
    if options.lidar_height_once and (options.statics is None or options.mount != "column"):
        raise SystemExit("--lidar-height-once: needs --statics, column lidar")
    if options.gate_as_field is not None:
        options.gate_as_field = json.loads(options.gate_as_field.read_text())["let_go_at_stroke"][options.plan]
    if options.tree_heights is not None:
        if options.statics is None:
            raise SystemExit("--tree-heights: needs --statics")
        options.tree_heights = json.loads(options.tree_heights.read_text())
        options.tree_heights["yard_slope"] = np.array(options.tree_heights["yard_slope"])
    if options.grasp_depth is not None:
        if options.statics is None:
            raise SystemExit("--grasp-depth: needs --statics")
        options.grasp_depth = json.loads(options.grasp_depth.read_text())["less_law_m"][options.plan]
    if options.feedback_noise is not None:
        options.feedback_noise = json.loads(options.feedback_noise.read_text())
    if hasattr(modules[1], "configure"):
        scales = {k: float(v) for k, v in (x.split("=") for x in options.elastic_scale)}
        modules[1].configure(scales, *([options.statics] if options.statics else []))
    if options.crane_settings:
        if not options.idle_off or seq is None or options.measure != "absolute":
            raise SystemExit("--crane-settings: needs --idle-off, --release-seq, --measure absolute")
        options.boom_i = 0.05
    elif "mpc-transfer" in options.change:
        raise SystemExit("--change mpc-transfer: needs --crane-settings")
    if options.lidar_true and (
        options.lidar_tf_nominal or options.mount != "column" or options.perception != "perception"
    ):
        raise SystemExit("--lidar-true: --perception perception, column lidar, not with --lidar-tf-nominal")
    if options.detector is not None and not (
        options.detector_clutter and options.jaw_occlusion and options.crane_settings
        and options.elastic_joints and options.elastic == "elastic"
        and options.mount == "column" and options.perception == "perception"
    ):
        raise SystemExit("--detector: needs --perception perception --mount column --detector-clutter "
                         "--jaw-occlusion --crane-settings --elastic elastic --elastic-joints")
    if options.grasp_com is not None:
        options.grasp_com = json.loads(options.grasp_com.read_text())[options.plan]
    if options.in_hand_offset is not None:
        if options.grasp_com or options.grasp_shift_sd:
            raise SystemExit("--in-hand-offset: moves block and mass itself, not with --grasp-com, --grasp-shift-sd")
        options.in_hand_offset = {
            k: np.array(v, float) for k, v in json.loads(options.in_hand_offset.read_text()).items()
        }
        options.in_hand_bias = options.in_hand_offset["bias_sd"] / IN_HAND_SD
    options.seed = 0 if options.seed is None else options.seed
    options.segments = options.segments or Path.home() / f"cbs_replay_{options.day}"
    return options, modules


def transfer_start(options, slot):
    run = (RUNS_1116 if options.day == "1116" else RUNS)[options.plan]
    run = run[slot] if isinstance(run, dict) else run
    path = sorted(options.segments.glob(f"*-{run}_{slot}_transfer.npz"))
    if not path:
        raise SystemExit(f"no transfer segment for {run} {slot} in {options.segments}")
    with contextlib.redirect_stdout(io.StringIO()):
        segment = replay.load_segment(path[0])
    if not segment["rail"]:
        raise SystemExit(
            f"{path[0]}: no gripper rail joint, the jaws need the recorded q8"
        )
    return segment["q"][0]


def in_hand_offsets(options, n):
    """--in-hand-offset: block off the jaw centre per grasp, m in the mount frame; one stream per plan and seed."""
    o, rng = options.in_hand_offset, actuation.stream(options.seed, f"in_hand {options.plan}")
    return o["mean"] + rng.normal(0.0, o["wall_sd"]) + rng.normal(0.0, o["grasp_sd"], (n, 2))


def hangs(options, slots):
    """--statics: block centre under the TCP per grasp, m; depth at the pickup by its reach, scatter, slip."""
    s, rng = options.statics, actuation.stream(options.seed, f"depth {options.plan}")
    reach = np.array([s["pickup_reach_m"][options.plan][k] for k in slots])
    depth = s["HANG_CAPTURE_m"] + s["HANG_CAPTURE_per_m"] * (reach - s["HANG_REACH_m"])
    drawn = rng.normal(0.0, s["HANG_sd_m"], len(slots))
    if options.grasp_depth is not None:  # a slot without a value keeps the draw
        drawn = np.array([options.grasp_depth.get(k, d) for k, d in zip(slots, drawn)])
    if options.tree_heights is not None:
        depth = depth + options.tree_heights["reading_high_m"]
    return depth + drawn + s["SLIP_Z_m"]


def unit(x):
    return np.asarray(x, float) / np.linalg.norm(x)


def targets(item, previous, placed):
    """wall_plan_server: target (world xyz), block yaw, approach xy for one plan item."""
    yaw = np.radians(item.get("yaw_deg", 0.0))
    if "absolute_position" in item:
        position = np.asarray(item["absolute_position"], float)
    else:
        ref_item, (rx, ry, rz, ryaw) = placed[item["relative_to_world_model"]]
        ref_yaw = np.radians(ref_item.get("yaw_deg", 0.0))
        dyaw = W.wrap(ryaw - ref_yaw, np.pi)  # block is 180 deg symmetric
        c, s = np.cos(dyaw), np.sin(dyaw)
        o = item["offset"]
        position = np.array(
            [rx + c * o[0] - s * o[1], ry + s * o[0] + c * o[1], rz + o[2]]
        )
        yaw = W.wrap(ryaw + yaw - ref_yaw)
    plan_position = np.asarray(
        item.get("absolute_position", item.get("fallback_absolute_position"))
    )
    approach = position[:2].copy()
    if previous is not None and abs(plan_position[2] - previous[2]) < 1e-3:
        approach += APPROACH_LATERAL * unit(plan_position[:2] - previous[:2])
    return position, yaw, approach, plan_position


def main(argv=None) -> int:
    options, (perception, elastic) = arguments(argv)
    rng = {
        k: actuation.stream(options.seed, k)
        for k in ("perception", "shift", "yaw", "tilt", "bias", "pickup")
    }
    if hasattr(perception, "configure"):
        scales = {
            k: float(v) for k, v in (s.split("=") for s in options.perception_scale)
        }
        extra = {"nominal_tf": True} if options.lidar_tf_nominal else {}
        if options.lidar_true:
            extra["set_s"] = True
        lidar = perception.configure(scales or None, rng["perception"], **extra)
        if options.lidar_map:
            lidar.map = perception.AngleMap(options.lidar_map, lidar.seed)
        if options.lidar_height_once:
            lidar.height = lidar.height_line()
        lidar.encoder_step = options.encoder_step
        if options.detector:
            from detector import Detector

            settings = {k: json.loads(v) for k, v in (s.split("=") for s in options.detector_set)}
            lidar.detector = Detector(options.detector, options.detector_clutter, settings)
            lidar.detector.by_view = options.clutter_by_view
    plan = yaml.safe_load(PLANS.read_text())["wall_plans"][options.plan]
    items = plan["sequence"]
    blocks = [plan["block_bindings"][it["id"]] for it in items]
    build = unit(
        np.subtract(
            items[1]["fallback_absolute_position"][:2],
            items[0]["absolute_position"][:2],
        )
    )
    u = -build  # along the course, K0
    ground = min(
        it.get("absolute_position", it.get("fallback_absolute_position"))[2]
        for it in items
    )
    recessed = [
        it.get("absolute_position", it.get("fallback_absolute_position"))[2] > ground
        for it in items
    ]
    world = W.World(options, blocks, recessed, perception, elastic, rng["bias"])
    moves = Moves(options)
    if "mpc-transfer" in options.change:
        world.mpc = mpc.Mpc(options, moves)
    seq = Sequence(world, moves, options, rng["pickup"])
    started, rows, placed, previous = time.perf_counter(), [], {}, None
    true_placed = {}  # slot -> (plan item, true world pose): what a block really seats on
    slots, refined = [it["id"] for it in items], {}  # refined: K0 refine pose per slot
    trace, flown, tracks = {}, {}, {}
    offsets = None if options.in_hand_offset is None else in_hand_offsets(options, len(items))
    depth = dict(zip(slots, hangs(options, slots))) if options.statics else {}
    for item, block in zip(items, blocks):
        slot, plan_item = item["id"], item
        if options.plan_targets or options.absolute_placement:
            item = {
                "absolute_position": item.get("fallback_absolute_position"),
                **item,
            }
        if options.second_pitch and slot == "c0_b1" and "offset" in item:
            o = np.asarray(item["offset"], float)
            item = {**item, "offset": (o * options.second_pitch / np.hypot(*o[:2])).tolist()}
        T_w, yaw_w, A_w, previous_next = targets(item, previous, placed)
        previous = previous_next
        if options.tree_heights is not None:
            if "absolute_position" in item:
                T_w[2] -= options.tree_heights["first_rest_m"]
            else:
                T_w[2] -= options.tree_heights["yard_slope"] @ (
                    T_w[:2] - placed[item["relative_to_world_model"]][1][:2])
        T, A = W.to_k0(T_w), approach_k0(A_w, T_w, options.day)
        yaw = W.wrap(yaw_w + np.pi)
        shift = (
            rng["shift"].normal(0.0, options.grasp_shift_sd, 2)
            if options.grasp_shift_sd
            else (0, 0)
        )
        com = options.grasp_com[slot] if options.grasp_com else (0.0, 0.0)
        if offsets is not None:
            com = offsets[slots.index(slot)]
            shift = shift + com
        turn = (
            rng["yaw"].normal(options.grasp_yaw_mean, options.grasp_yaw_sd)
            if options.grasp_yaw_sd
            else options.grasp_yaw_mean
        )
        if world.pads is not None:
            shift, turn = world.pads.grasp(shift)
            com = shift
        world.attach(
            block,
            transfer_start(options, slot),
            turn,
            shift,
            rng["tilt"].normal(0.0, options.grasp_tilt_sd),
            com,
            depth.get(slot),
        )
        if world.place_of is not None:
            world.place_of.attached()
        first, seq.slot = len(world.log), slot
        if world.near is not None:
            world.near.last, world.near.log = None, []
        ref = item.get("relative_to_world_model") if "absolute_position" not in item else None
        away = W.to_k0(A_w) - T[:2]  # off the face the block is set against; start, bridge: 0
        hold = options.release_along * away / max(np.hypot(*away), 1e-9) * (np.hypot(*away) > 0.01)
        ev = seq.place(
            block, T, yaw, A, ref and (blocks[slots.index(ref)], refined[ref]), hold
        )
        row = {
            "plan": options.plan,
            "seed": options.seed,
            "slot": slot,
            "block": block,
            "kind": {"c0_b0": "start", "c0_b1": "neighbour", "c1_b0": "bridge"}[slot],
            "status": ev["status"],
            "r_k0_m": round(float(np.hypot(*T[:2])), 3),
            "target_x": T_w[0],
            "target_y": T_w[1],
            "target_z": T_w[2],
        }
        if offsets is not None:
            row["offset_x_mm"], row["offset_y_mm"] = 1e3 * com
        if depth:
            row["hang_mm"] = 1e3 * depth[slot]
        row.update(budget(ev, world.log[first:], T, yaw, A, u))
        if options.transfer_log:
            flown[slot], logs = mpc.transfers(ev, world.log[first:], W.LOG, moves.model, W.MASS)
            tracks.update({f"{slot}_{k}": x.astype(np.float32) for k, x in enumerate(logs)})
        if options.trace and world.near is not None:
            trace[f"{slot}_near"] = np.array(world.near.log)
        if options.trace and "t_stroke" in ev and "t_lo" in ev and ev["steps"]:  # none: re-entry met something
            log = np.asarray(world.log[first:])
            trace[f"{slot}_log"] = log[log[:, 0] >= ev["steps"][-1]["t"]].astype(np.float32)
            trace[f"{slot}_ev"] = np.r_[ev["t_stroke"], ev["t_lo"], ev.get("t_release", np.nan),
                                        T, u]
        if "refine" in ev:
            R = refined[slot] = ev["refine"]
            placed[slot] = (item, (*W.to_world(R[:3]), W.wrap(R[3] - np.pi)))
            row["truth"] = truth = ev["truth"]
            true_placed[slot] = (plan_item, (*W.to_world(truth[:3]), W.wrap(truth[3] - np.pi)))
            if plan_item.get("relative_to_world_model", slot) in true_placed:
                S_w, S_yaw, _, _ = targets(plan_item, None, true_placed)
                seat = truth[:2] - W.to_k0(S_w)[:2]
                row["f_seat_along_mm"] = 1e3 * float(seat @ u)
                row["f_seat_cross_mm"] = 1e3 * float(seat @ np.array([-u[1], u[0]]))
                row["yaw_seat_mrad"] = 1e3 * W.wrap(truth[3] - W.wrap(S_yaw + np.pi), np.pi)
            if slot == "c0_b1" and "c0_b0" in placed:
                b0 = next(r for r in rows if r["slot"] == "c0_b0")
                row["pitch_m"] = float((R[:2] - b0["refine"][:2]) @ u)
                row["pitch_true_m"] = float((ev["truth"][:2] - b0["truth"][:2]) @ u)
            row["refine"] = R
        rows.append(row)
        print(
            f"{slot} {block} {ev['status']}: "
            + " ".join(
                f"{k} {row[k]:+.0f}"
                for k in row
                if k.endswith(("along_mm", "cross_mm"))
                and k[0] in "bcdef"
                and "_first" not in k
            ),
            flush=True,
        )
        if ev["status"] != "ok":
            break
    wall = time.perf_counter() - started
    print(f"{world.t:.0f} s simulated in {wall:.0f} s, x{world.t / wall:.1f} real time")
    out = options.out or Path(f"{options.plan}_s{options.seed}.csv")
    keys = list(
        dict.fromkeys(k for r in rows for k in r if k not in ("refine", "truth"))
    )
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in rows
        )
    if options.trace:
        np.savez_compressed(out.with_suffix(".npz"), **trace)
    if options.transfer_log:
        name = str(out.with_suffix("")) + "_transfer"
        Path(name + ".json").write_text(json.dumps(flown))
        np.savez_compressed(name, **tracks)
    print(f"-> {out}")
    return (
        0 if all(r["status"] == "ok" for r in rows) and len(rows) == len(items) else 1
    )


if __name__ == "__main__":
    sys.exit(main())
