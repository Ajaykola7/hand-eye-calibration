"""A simulated calibration session: a robot moves a camera round a target and both report what they measure.

Everything true is known here, which a real session never has: the camera's pose on the gripper, the target's pose
in the base, and how wrong each measurement is.
"""

from __future__ import annotations

import os

import numpy as np

from . import se3, solve

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

K = np.array([[1400.0, 0.0, 640.0], [0.0, 1400.0, 480.0], [0.0, 0.0, 1.0]])       # a 1280 x 960 camera
WIDTH, HEIGHT, MARGIN = 1280, 960, 20


def target_points(columns=7, rows=5, pitch=0.03):
    """The corners of a flat calibration target, in metres, centred on its own origin."""
    x, y = np.meshgrid((np.arange(columns) - (columns - 1) / 2) * pitch, (np.arange(rows) - (rows - 1) / 2) * pitch)
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def true_setup(rng):
    """A camera bolted to the gripper somewhat off its axis, and a target lying in front of the robot."""
    X = se3.motion(se3.random_rotation(rng, np.radians(40)), np.array([0.03, -0.04, 0.08]) + rng.normal(0, 0.01, 3))
    Z = se3.motion(se3.exp(rng.normal(0, 0.05, 3)), np.array([0.5, 0.0, 0.02]) + rng.normal(0, 0.02, 3))
    return X, Z


def in_view(pixels):
    """Whether every corner lands inside the picture with a little room to spare."""
    return bool((pixels[:, 0] > MARGIN).all() and (pixels[:, 0] < WIDTH - MARGIN).all()
                and (pixels[:, 1] > MARGIN).all() and (pixels[:, 1] < HEIGHT - MARGIN).all())


def looking_at_the_target(rng, spread, one_axis=False):
    """The target's pose in a camera that looks at it from 0.35 to 0.55 m away, tilted up to `spread` degrees off
    straight on and rolled about its own view by up to as much again. With `one_axis` every tilt is about the
    same axis and there is no roll. A view that cuts the target off is drawn again."""
    while True:
        seen = one_view(rng, spread, one_axis)
        if in_view(solve.project(K, seen, target_points())):
            return seen


def one_view(rng, spread, one_axis):
    tilt = np.radians(rng.uniform(-spread, spread))
    if one_axis:
        about, roll = np.array([1.0, 0.0, 0.0]), 0.0
    else:
        direction = rng.uniform(0, 2 * np.pi)
        about, roll = np.array([np.cos(direction), np.sin(direction), 0.0]), np.radians(rng.uniform(-spread, spread))
    facing = se3.exp([np.pi, 0.0, 0.0])                                             # the camera looks down its z axis at the target's face
    R = se3.exp([0.0, 0.0, roll]) @ facing @ se3.exp(about * tilt)
    aim = rng.normal(0, 0.01, 2)                                                    # where on the target the camera is pointed, roughly its middle
    return se3.motion(R, np.array([aim[0], aim[1], rng.uniform(0.35, 0.55)]))


def session(rng, stations=15, spread=40.0, pixel_noise=0.3, robot_rotation=0.02, robot_translation=0.00005, one_axis=False):
    """One calibration session.

    Returns a dict: the true X and Z; the gripper poses as the robot reports them (true pose disturbed by
    `robot_rotation` degrees and `robot_translation` metres); the pixels the camera saw (true projection plus
    `pixel_noise`); and the target's poses in the camera as worked out from those pixels.
    """
    import cv2

    X, Z = true_setup(rng)
    points = target_points()
    gripper, pixels, camera = [], [], []
    for _ in range(stations):
        seen = looking_at_the_target(rng, spread, one_axis)
        true_gripper = Z @ se3.inverse(seen) @ se3.inverse(X)
        wobble = se3.motion(se3.exp(rng.normal(0, np.radians(robot_rotation), 3)), rng.normal(0, robot_translation, 3))
        gripper.append(true_gripper @ wobble)
        marks = solve.project(K, seen, points) + rng.normal(0, pixel_noise, (len(points), 2))
        found, rotation, shift = cv2.solvePnP(points, marks, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not found:
            raise RuntimeError("the target's pose could not be worked out from its pixels")
        pixels.append(marks)
        camera.append(se3.motion(se3.exp(rotation.ravel()), shift.ravel()))
    return {"X": X, "Z": Z, "gripper": gripper, "pixels": pixels, "camera": camera, "points": points}


def errors(X, truth):
    """How far an estimate of X is from the truth: degrees of rotation and millimetres of translation."""
    return se3.angle_between(X[:3, :3], truth[:3, :3]), float(1000 * np.linalg.norm(X[:3, 3] - truth[:3, 3]))
