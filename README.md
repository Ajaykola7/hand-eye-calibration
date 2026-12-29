# hand-eye-calibration

Where exactly is the camera on the robot's gripper? Hand-eye calibration answers it by moving the robot to a few
stations, looking at a fixed target from each, and solving the equation AX = XB. This repository has three
closed-form solvers and the usual refinement on pixel error, written from scratch in NumPy, and a simulated robot
cell where the true answer is known, so that every method can be scored.

Three findings. How the stations are chosen matters far more than which solver is used: the three closed forms
are as accurate as one another to within 0.03 mm, while tilting the camera through 40 degrees in place of 5 makes
the answer about 16 times better. Turning about one axis only, the easiest mistake to make with a robot, leaves
the camera's position wrong by metres. And the standard advice to finish by refining on pixel error is right only
while the camera is the less accurate instrument: with a perfect robot it makes the answer 11 times better, and
with a robot whose reported poses are off by 0.08 degrees and 0.2 mm it makes the answer 3 times worse.

## Results

![Error in the camera's position against the number of stations and against how far the camera tilts; closed form
against refined as the robot's own error grows; and the pixel error left after refining](docs/overview.png)

Each number is the median over 200 simulated sessions. Unless a row says otherwise, a session has 15 stations, the
camera tilts up to 40 degrees away from straight on, corners are found to 0.3 pixels, and the robot reports its
poses to 0.02 degrees and 0.05 mm.

**The three solvers**

| | Rotation error | Position error |
|---|---|---|
| Tsai-Lenz | 0.060° | 0.55 mm |
| Park-Martin | 0.061° | 0.55 mm |
| Kronecker product | 0.060° | 0.55 mm |

**The stations**

| Stations | 3 | 4 | 6 | 10 | 15 | 25 | 40 |
|---|---|---|---|---|---|---|---|
| Position error (mm) | 2.29 | 1.41 | 1.04 | 0.76 | 0.55 | 0.42 | 0.34 |
| One session in ten is worse than (mm) | 6.68 | 3.69 | 1.98 | 1.32 | 1.02 | 0.74 | 0.57 |

| Largest tilt | 5° | 10° | 20° | 40° | 60° |
|---|---|---|---|---|---|
| Rotation error | 0.785° | 0.350° | 0.152° | 0.061° | 0.035° |
| Position error (mm) | 8.29 | 3.63 | 1.44 | 0.53 | 0.31 |

| | Rotation error | Position error |
|---|---|---|
| 15 stations, tilting about every axis | 0.065° | 0.6 mm |
| 15 stations, tilting about one axis only | 13° to 85° | 2.8 m to 17.9 m |

**Refining on the pixels** (position error in mm, closed form → refined)

| Robot's error | exact | 0.005°, 0.0125 mm | 0.02°, 0.05 mm | 0.08°, 0.2 mm |
|---|---|---|---|---|
| Corners to 0.1 px | 0.19 → 0.02 | 0.19 → 0.13 | 0.21 → 0.52 | 0.36 → 2.03 |
| Corners to 0.3 px | 0.58 → 0.05 | 0.57 → 0.13 | 0.59 → 0.52 | 0.66 → 2.05 |
| Corners to 1 px | 1.93 → 0.17 | 1.93 → 0.21 | 1.92 → 0.53 | 1.98 → 2.07 |
| Pixel error left after refining, corners to 0.3 px | 0.30 | 0.33 | 0.59 | 2.05 |

- **The solver is not the choice that matters.** The three closed forms reach the rotation by different algebra,
  and their errors are within 0.003 degrees and 0.03 mm of one another in every setting where calibration works.
  This Park-Martin matches OpenCV's to better than a billionth of a millimetre on the same sessions, and this
  Tsai-Lenz is within 0.11 mm of OpenCV's at worst.
- **More stations help slowly.** Four times as many, 10 to 40, halve the error, as averaging should. Three is the
  least that works at all, and one three-station session in ten is out by more than 6.7 mm.
- **More tilt helps fast.** Each doubling of the tilt more than halves the error. Going from 20 to 40 degrees
  with the same 15 stations took it from 1.44 to 0.53 mm; going from 15 stations to 40 at the same tilt took it
  from 0.55 to 0.34 mm.
- **One axis is no calibration.** If every station tilts the camera about the same axis, the camera's position
  along that axis does not appear in the equations at all, and the answer is wrong by metres, not millimetres.
  Each solver still returns a number. `calibrate` measures how spread out the rotation axes are (0.003 to 0.12
  for these sessions against 0.61 to 0.98 for ordinary ones) and refuses below 0.2.
- **The closed form is as good as the camera; the refinement is as good as the robot.** Read the table by rows
  and then by columns. The closed form's error follows the corner noise and hardly notices the robot's. The
  refined error follows the robot's and hardly notices the corners. The closed form goes through the target's
  pose as worked out from each picture, which is poor along the line of sight. The refinement skips that and
  trusts the robot's poses completely, at the end of a lever as long as the distance to the target.
- **So refining is a bet on the robot.** It pays 11 to 1 with an exact robot, evens out at about 0.02 degrees with
  0.3-pixel corners, and loses 3 to 1 at 0.08 degrees. It also makes the rotation worse sooner than the position:
  at 0.02 degrees the refined rotation error is 0.128°, twice the closed form's 0.064°.
- **The refinement tells on itself.** Where it clearly helped, the pixel error it left was about the corner noise
  (0.30 and 0.33 against 0.3). Where it was no better, or worse, the error left was about twice the corner noise
  or more (0.59 and 2.05). A session that ends with much more pixel error than the corner detector accounts for
  should keep the closed-form answer.

## How it works

1. **The equation** ([`handeye/solve.py`](handeye/solve.py)). The robot reports the gripper's pose G at each
   station, and the camera gives the target's pose C in its own frame. The camera's pose on the gripper, X, never
   changes and neither does the target, so G X C is the same at every station. Between two stations that becomes
   A X = X B, with A the gripper's motion and B the camera's. Every pair of stations is used.
2. **Three rotations, one translation.** Tsai and Lenz (1989) solve three linear equations per motion for a
   scaled rotation axis. Park and Martin (1994) find the rotation that best carries the camera's rotation vectors
   onto the gripper's. The Kronecker form (Andreff et al., 2001) is linear in the rotation's nine entries. With
   the rotation known, the translation is one least-squares solve shared by all three.
3. **Refining on the pixels.** Starting from a closed-form answer, Levenberg-Marquardt adjusts the camera's pose
   on the gripper and the target's pose in the base, twelve numbers, to make the target's corners land where the
   camera saw them.
4. **The simulated cell** ([`handeye/world.py`](handeye/world.py)). A 7 by 5 target of 30 mm squares, seen from
   0.35 to 0.55 m by a 1280 by 960 camera. The robot's reported pose is its true pose with a small random
   rotation and shift. Corners get Gaussian noise, and the target's pose in each picture is found from them by
   OpenCV's `solvePnP`. A view that cuts the target off is drawn again.
5. **Rotations** ([`handeye/se3.py`](handeye/se3.py)): rotation vectors to matrices and back, including turns
   near zero and near half a turn, and the nearest rotation to a matrix.

## Limits

- **Simulated throughout.** No real robot or camera was used. The findings are about the mathematics under stated
  noise, and the noise levels are assumptions.
- **The robot's error is drawn afresh at each station.** A real arm's error comes mostly from its joints and
  links and so repeats from pose to pose. Errors like that would not average out as these do.
- **A perfect lens.** The camera's focal length and centre are taken as known exactly and there is no distortion.
  Errors there would look to the refinement like errors in the robot.
- **The refinement weighs only the pixels.** One that also allowed for error in the robot's poses, each weighed
  by its own noise, would be expected to behave well across the whole table. It is not built here.
- **Camera on the gripper only.** A camera fixed in the room looking at a target on the gripper is the same
  equation with the gripper poses inverted; a test checks that this is exact, and it was not studied further.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 run_study.py               # about 6 minutes; --quick for 30 sessions per setting
python3 scripts/plot.py
```

```python
from handeye import solve
X = solve.calibrate(gripper_poses, target_poses_in_camera)        # lists of 4 by 4 matrices
```

## Tests

21 tests. Rotations: vectors there and back, tiny and half turns, a known rotation, inverses, the nearest
rotation. Solving: every method exact on exact data; the motions satisfying AX = XB; a camera fixed in the room;
Park-Martin matching OpenCV; too few stations refused; one-axis sessions refused, and not crashing when forced;
more stations and wider tilts giving a better answer. Refining: projection matching OpenCV; the truth left alone;
recovery from a bad start; beating the closed form with an exact robot and leaving only the corner noise. The
cell: sessions consistent; the target in view; noise of the size asked for. The study: its two helpers.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). Methods: Tsai and Lenz, "A new technique for fully autonomous and efficient 3D
robotics hand/eye calibration" (1989); Park and Martin, "Robot sensor calibration: solving AX = XB on the Euclidean
group" (1994); Andreff, Horaud and Espiau, "Robot hand-eye calibration using structure-from-motion" (2001).
