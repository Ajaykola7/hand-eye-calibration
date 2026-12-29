"""Every experiment in the README: simulated calibration sessions with the truth known. About 5 minutes.

    python3 run_study.py               # writes results/study.json
    python3 run_study.py --quick       # 30 sessions per setting in place of 200

For each setting: the median error of each method over many sessions, in degrees and millimetres.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from handeye import se3, solve, world

ROOT = pathlib.Path(__file__).resolve().parent
ROBOT = {"robot_rotation": 0.02, "robot_translation": 0.00005}       # what a good industrial arm repeats to: 0.02 degrees and 0.05 mm


def one(seed, refined=True, **setting):
    """The errors of every method on one session."""
    made = world.session(np.random.default_rng(seed), **setting)
    out = {name: world.errors(solve.calibrate(made["gripper"], made["camera"], name, strict=False), made["X"]) for name in solve.METHODS}
    spread = solve.axes_spread(solve.relative(made["gripper"], made["camera"])[0])
    out["spread of the rotation axes"] = (spread, spread)
    if refined:
        X = solve.calibrate(made["gripper"], made["camera"], strict=False)
        X, _, left = solve.refine(X, solve.target_in_base(made["gripper"], made["camera"], X), made["gripper"], made["pixels"], world.K, made["points"])
        out["Park-Martin, refined on the pixels"] = world.errors(X, made["X"])
        out["pixel error left"] = (left, left)
    return out


def summary(rows):
    """Median and 90th percentile of each method's two errors over the sessions."""
    out = {}
    for name in rows[0]:
        pairs = np.array([row[name] for row in rows])
        out[name] = {"rotation_deg": float(np.median(pairs[:, 0])), "translation_mm": float(np.median(pairs[:, 1])),
                     "rotation_deg_90": float(np.percentile(pairs[:, 0], 90)), "translation_mm_90": float(np.percentile(pairs[:, 1], 90)),
                     "smallest": float(pairs[:, 0].min()), "largest": float(pairs[:, 0].max())}
    return out


def study(sessions, first_seed, **setting):
    return summary([one(first_seed + k, **setting) for k in range(sessions)])


def against_opencv(sessions):
    """The largest difference between these solvers and OpenCV's on the same sessions."""
    import cv2

    out = {}
    for name, flag in (("Tsai-Lenz", cv2.CALIB_HAND_EYE_TSAI), ("Park-Martin", cv2.CALIB_HAND_EYE_PARK)):
        rotation, shift = [], []
        for k in range(sessions):
            made = world.session(np.random.default_rng(9000 + k))
            mine = solve.calibrate(made["gripper"], made["camera"], name)
            R, t = cv2.calibrateHandEye([g[:3, :3] for g in made["gripper"]], [g[:3, 3] for g in made["gripper"]],
                                        [c[:3, :3] for c in made["camera"]], [c[:3, 3] for c in made["camera"]], method=flag)
            theirs = se3.motion(R, t.ravel())
            rotation.append(se3.angle_between(mine[:3, :3], theirs[:3, :3]))
            shift.append(1000 * np.linalg.norm(mine[:3, 3] - theirs[:3, 3]))
        out[name] = {"largest_rotation_difference_deg": float(max(rotation)), "largest_translation_difference_mm": float(max(shift)),
                     "median_translation_difference_mm": float(np.median(shift))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="30 sessions per setting")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "results/study.json")
    arguments = parser.parse_args()
    sessions = 30 if arguments.quick else 200
    begin = time.time()
    results = {"sessions": sessions, "defaults": {"stations": 15, "spread_deg": 40, "pixel_noise": 0.3, **ROBOT}}

    results["by_stations"] = {str(n): study(sessions, 1000, stations=n) for n in (3, 4, 6, 10, 15, 25, 40)}
    print("stations:", {n: round(row["Park-Martin"]["translation_mm"], 2) for n, row in results["by_stations"].items()}, flush=True)
    results["by_spread"] = {str(s): study(sessions, 2000, spread=float(s)) for s in (5, 10, 20, 40, 60)}
    print("spread:", {s: round(row["Park-Martin"]["translation_mm"], 2) for s, row in results["by_spread"].items()}, flush=True)
    results["one_axis"] = {"tilts about every axis": study(sessions, 3000), "tilts about one axis only": study(sessions, 3000, one_axis=True)}
    print("one axis:", {k: round(v["Park-Martin"]["translation_mm"], 2) for k, v in results["one_axis"].items()}, flush=True)
    results["by_noise"] = {}
    for pixels in (0.1, 0.3, 1.0):
        for scale in (0.0, 0.25, 1.0, 4.0):
            row = study(sessions, 4000, pixel_noise=pixels, robot_rotation=scale * ROBOT["robot_rotation"], robot_translation=scale * ROBOT["robot_translation"])
            results["by_noise"][f"{pixels} px, robot x{scale}"] = {"pixel_noise": pixels, "robot_scale": scale, **row}
            print(f"noise {pixels} px, robot x{scale}: closed form {row['Park-Martin']['translation_mm']:.3f} mm, refined "
                  f"{row['Park-Martin, refined on the pixels']['translation_mm']:.3f} mm", flush=True)
    results["against_opencv"] = against_opencv(min(sessions, 100))
    print("against OpenCV:", results["against_opencv"], flush=True)
    results["minutes"] = (time.time() - begin) / 60
    arguments.out.parent.mkdir(exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {results['minutes']:.1f} minutes")


if __name__ == "__main__":
    main()
