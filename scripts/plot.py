"""The figure in the README, from results/study.json.

    python3 scripts/plot.py        (after run_study.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, RED, GREY, GREEN, ORANGE = "#1a73e8", "#d93025", "#5f6368", "#188038", "#f29900"
CLOSED, REFINED = "Park-Martin", "Park-Martin, refined on the pixels"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/study.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not arguments.results.exists():
        raise SystemExit(f"{arguments.results} is missing: run `python3 run_study.py` first")
    results = json.loads(arguments.results.read_text())
    figure, ((stations, spread), (noise, left)) = plt.subplots(2, 2, figsize=(13, 9))

    for axis, table, label in ((stations, results["by_stations"], "stations the robot stopped at"),
                               (spread, results["by_spread"], "largest tilt away from straight on (degrees)")):
        x = [float(key) for key in table]
        axis.plot(x, [row[CLOSED]["translation_mm"] for row in table.values()], "o-", color=BLUE, label="closed form: typical session")
        axis.plot(x, [row[CLOSED]["translation_mm_90"] for row in table.values()], "o--", color=BLUE, alpha=0.45, label="closed form: one session in ten is worse")
        axis.plot(x, [row[REFINED]["translation_mm"] for row in table.values()], "s-", color=ORANGE, label="refined on the pixels: typical session")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(x)
        axis.set_xticklabels([f"{value:g}" for value in x])
        axis.set_yticks([0.3, 0.5, 1, 2, 5, 10])
        axis.set_yticklabels(["0.3", "0.5", "1", "2", "5", "10"])
        axis.minorticks_off()
        axis.set_xlabel(label)
        axis.set_ylabel("error in the camera's position (mm)")
        axis.legend(frameon=False, fontsize=9)
    stations.set_title("More stations help slowly")
    spread.set_title("Tilting the camera further helps fast")

    rows = list(results["by_noise"].values())
    scales = sorted({row["robot_scale"] for row in rows})
    for pixels, colour in zip(sorted({row["pixel_noise"] for row in rows}), (GREEN, BLUE, RED)):
        chosen = sorted((row for row in rows if row["pixel_noise"] == pixels), key=lambda row: row["robot_scale"])
        where = range(len(scales))
        noise.plot(where, [row[CLOSED]["translation_mm"] for row in chosen], "o-", color=colour, label=f"{pixels:g} px corner noise, closed form")
        noise.plot(where, [row[REFINED]["translation_mm"] for row in chosen], "s--", color=colour, label=f"{pixels:g} px, refined on the pixels")
        left.plot(where, [row["pixel error left"]["translation_mm"] for row in chosen], "o-", color=colour, label=f"{pixels:g} px corner noise")
        left.axhline(pixels, color=colour, lw=0.8, ls=":")
    for axis in (noise, left):
        axis.set_xticks(range(len(scales)))
        axis.set_xticklabels(["exact" if scale == 0 else f"x{scale:g}" for scale in scales])
        axis.set_xlabel("error in the robot's reported poses (x1 is 0.02 degrees and 0.05 mm)")
        axis.set_yscale("log")
        axis.legend(frameon=False, fontsize=8.5)
    noise.set_ylabel("error in the camera's position (mm)")
    noise.set_title("Refining helps only while the camera is the weak link")
    left.set_ylabel("pixel error left after refining")
    left.set_title("The warning sign: more pixel error left than the corners explain")

    for axis in (stations, spread, noise, left):
        axis.grid(alpha=0.25, which="both")
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
