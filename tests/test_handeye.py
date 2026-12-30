import unittest

import numpy as np

import run_study
from handeye import se3, solve, world

EXACT = dict(pixel_noise=0.0, robot_rotation=0.0, robot_translation=0.0)


def exact_session(seed, **setting):
    """A session with no noise, in which the target's poses in the camera come straight from the truth.

    A session normally works those poses out from the pixels with OpenCV's pose solver, which stops at a tolerance
    of its own that differs from one machine to another. A test of what the calibration solvers do with exact
    input should not depend on that.
    """
    made = world.session(np.random.default_rng(seed), **{**EXACT, **setting})
    made["camera"] = [se3.inverse(g @ made["X"]) @ made["Z"] for g in made["gripper"]]
    return made


class Motions(unittest.TestCase):
    def test_rotation_vectors_there_and_back(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            vector = rng.normal(size=3)
            vector *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(vector)
            R = se3.exp(vector)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R), 1.0)
            np.testing.assert_allclose(se3.log(R), vector, atol=1e-9)

    def test_tiny_and_half_turns(self):
        np.testing.assert_allclose(se3.log(se3.exp([1e-10, -2e-10, 3e-10])), [1e-10, -2e-10, 3e-10], atol=1e-15)
        np.testing.assert_allclose(se3.exp(np.zeros(3)), np.eye(3))
        for axis in ([1.0, 0, 0], [0, 1.0, 0], [0.6, 0, 0.8], [-0.48, 0.6, 0.64]):
            for angle in (np.pi, np.pi - 1e-7):
                back = se3.log(se3.exp(np.array(axis) * angle))
                self.assertAlmostEqual(np.linalg.norm(back), angle, places=5)
                np.testing.assert_allclose(se3.exp(back), se3.exp(np.array(axis) * angle), atol=1e-6)

    def test_a_known_rotation(self):
        np.testing.assert_allclose(se3.exp([0, 0, np.pi / 2]) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(se3.skew([1, 2, 3]) @ [4, 5, 6], np.cross([1, 2, 3], [4, 5, 6]))
        self.assertAlmostEqual(se3.angle_between(np.eye(3), se3.exp([0, 0.2, 0])), np.degrees(0.2))

    def test_inverse_and_six_numbers(self):
        rng = np.random.default_rng(1)
        T = se3.motion(se3.random_rotation(rng), rng.normal(size=3))
        np.testing.assert_allclose(T @ se3.inverse(T), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(se3.from_vector(se3.to_vector(T)), T, atol=1e-10)

    def test_nearest_rotation(self):
        rng = np.random.default_rng(2)
        R = se3.random_rotation(rng)
        np.testing.assert_allclose(se3.nearest_rotation(3.7 * R), R, atol=1e-12)
        near = se3.nearest_rotation(R + 0.01 * rng.normal(size=(3, 3)))
        np.testing.assert_allclose(near @ near.T, np.eye(3), atol=1e-12)
        self.assertLess(se3.angle_between(near, R), 2.0)
        self.assertAlmostEqual(np.linalg.det(se3.nearest_rotation(np.diag([1.0, 1.0, -1.0]))), 1.0)   # never a mirror image


class Solving(unittest.TestCase):
    def test_every_method_is_exact_on_exact_data(self):
        for seed in range(5):
            made = exact_session(seed, stations=3 + 2 * seed)
            for name in solve.METHODS:
                rotation, shift = world.errors(solve.calibrate(made["gripper"], made["camera"], name, strict=False), made["X"])
                self.assertLess(rotation, 1e-6, name)
                self.assertLess(shift, 1e-5, name)

    def test_the_motions_satisfy_the_equation_they_are_named_for(self):
        made = exact_session(0, stations=5)
        A, B = solve.relative(made["gripper"], made["camera"])
        self.assertEqual(len(A), 10)                                                       # every two of five stations
        for a, b in zip(A, B):
            np.testing.assert_allclose(a @ made["X"], made["X"] @ b, atol=1e-7)
        np.testing.assert_allclose(solve.translation(A, B, made["X"][:3, :3]), made["X"][:3, 3], atol=1e-7)
        np.testing.assert_allclose(solve.target_in_base(made["gripper"], made["camera"], made["X"]), made["Z"], atol=1e-7)

    def test_a_camera_fixed_in_the_room_is_the_same_problem(self):
        """Eye to hand: the camera stands still and the target rides on the gripper. Feeding the inverse gripper
        poses to the same solver gives the camera's pose in the base."""
        rng = np.random.default_rng(3)
        camera_in_base = se3.motion(se3.random_rotation(rng), rng.normal(size=3))
        target_on_gripper = se3.motion(se3.random_rotation(rng, 0.5), 0.1 * rng.normal(size=3))
        gripper = [se3.motion(se3.random_rotation(rng, 1.2), rng.normal(size=3)) for _ in range(6)]
        seen = [se3.inverse(camera_in_base) @ g @ target_on_gripper for g in gripper]
        for name in solve.METHODS:
            found = solve.calibrate([se3.inverse(g) for g in gripper], seen, name)
            np.testing.assert_allclose(found, camera_in_base, atol=1e-7)

    def test_park_martin_matches_opencv(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        for seed in range(5):
            made = world.session(np.random.default_rng(seed))
            mine = solve.calibrate(made["gripper"], made["camera"], "Park-Martin")
            R, t = cv2.calibrateHandEye([g[:3, :3] for g in made["gripper"]], [g[:3, 3] for g in made["gripper"]],
                                        [c[:3, :3] for c in made["camera"]], [c[:3, 3] for c in made["camera"]], method=cv2.CALIB_HAND_EYE_PARK)
            np.testing.assert_allclose(mine, se3.motion(R, t.ravel()), atol=1e-9)

    def test_too_few_stations_and_mismatched_lists_are_refused(self):
        made = world.session(np.random.default_rng(0), stations=4, **EXACT)
        self.assertRaises(ValueError, solve.calibrate, made["gripper"][:2], made["camera"][:2])
        self.assertRaises(ValueError, solve.calibrate, made["gripper"], made["camera"][:3])
        self.assertRaises(KeyError, solve.calibrate, made["gripper"], made["camera"], "no such method")

    def test_turning_about_one_axis_is_refused_and_does_not_crash_when_forced(self):
        made = exact_session(4, one_axis=True)
        A, _ = solve.relative(made["gripper"], made["camera"])
        self.assertLess(solve.axes_spread(A), 1e-6)
        self.assertRaises(ValueError, solve.calibrate, made["gripper"], made["camera"])
        for name in solve.METHODS:
            self.assertTrue(np.isfinite(solve.calibrate(made["gripper"], made["camera"], name, strict=False)).all())
        varied = exact_session(4)
        self.assertGreater(solve.axes_spread(solve.relative(varied["gripper"], varied["camera"])[0]), 0.5)
        noisy = world.session(np.random.default_rng(4), one_axis=True)                     # real measurements blur the axis a little
        self.assertRaises(ValueError, solve.calibrate, noisy["gripper"], noisy["camera"])

    def test_more_stations_and_wider_tilts_give_a_better_answer(self):
        def median(**setting):
            made = [world.session(np.random.default_rng(k), **setting) for k in range(40)]
            return np.median([world.errors(solve.calibrate(m["gripper"], m["camera"], strict=False), m["X"])[1] for m in made])
        self.assertLess(median(stations=30), 0.7 * median(stations=5))
        self.assertLess(median(spread=40.0), 0.3 * median(spread=8.0))


class Refining(unittest.TestCase):
    def test_projection_matches_opencv(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is not installed")
        rng = np.random.default_rng(5)
        T = world.looking_at_the_target(rng, 40.0)
        theirs = cv2.projectPoints(world.target_points(), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], world.K, None)[0].reshape(-1, 2)
        np.testing.assert_allclose(solve.project(world.K, T, world.target_points()), theirs, atol=1e-8)

    def test_the_truth_leaves_no_pixel_error_and_is_left_alone(self):
        made = world.session(np.random.default_rng(6), stations=6, **EXACT)
        left = solve.pixel_errors(made["X"], made["Z"], made["gripper"], made["pixels"], world.K, made["points"])
        self.assertLess(np.abs(left).max(), 1e-6)
        X, Z, rms = solve.refine(made["X"], made["Z"], made["gripper"], made["pixels"], world.K, made["points"])
        np.testing.assert_allclose(X, made["X"], atol=1e-8)
        self.assertLess(rms, 1e-6)

    def test_refining_recovers_from_a_bad_start_when_the_robot_is_exact(self):
        made = world.session(np.random.default_rng(7), stations=10, pixel_noise=0.0, robot_rotation=0.0, robot_translation=0.0)
        start = se3.motion(se3.exp([0.03, -0.02, 0.04]), [0.004, -0.003, 0.005]) @ made["X"]
        X, _, rms = solve.refine(start, made["Z"], made["gripper"], made["pixels"], world.K, made["points"])
        rotation, shift = world.errors(X, made["X"])
        self.assertLess(rotation, 1e-4)
        self.assertLess(shift, 1e-3)

    def test_with_an_exact_robot_refining_beats_the_closed_form_and_leaves_only_the_pixel_noise(self):
        better, noise = 0, []
        for seed in range(12):
            made = world.session(np.random.default_rng(seed), pixel_noise=0.5, robot_rotation=0.0, robot_translation=0.0)
            first = solve.calibrate(made["gripper"], made["camera"])
            X, _, rms = solve.refine(first, solve.target_in_base(made["gripper"], made["camera"], first), made["gripper"], made["pixels"], world.K, made["points"])
            better += world.errors(X, made["X"])[1] < world.errors(first, made["X"])[1]
            noise.append(rms)
        self.assertGreaterEqual(better, 11)
        self.assertAlmostEqual(np.mean(noise), 0.5, delta=0.03)


class Sessions(unittest.TestCase):
    def test_a_session_is_consistent(self):
        made = world.session(np.random.default_rng(8), stations=7, **EXACT)
        self.assertEqual((len(made["gripper"]), len(made["camera"]), len(made["pixels"]), made["points"].shape), (7, 7, 7, (35, 3)))
        for g, c in zip(made["gripper"], made["camera"]):
            np.testing.assert_allclose(g @ made["X"] @ c, made["Z"], atol=1e-5)            # the target never moves (to the pose solver's tolerance)
        self.assertEqual(world.errors(made["X"], made["X"]), (0.0, 0.0))

    def test_the_target_stays_in_view(self):
        rng = np.random.default_rng(9)
        for spread in (5.0, 40.0, 60.0):
            for _ in range(200):
                seen = world.looking_at_the_target(rng, spread)
                self.assertTrue(world.in_view(solve.project(world.K, seen, world.target_points())))
                self.assertGreater(seen[2, 3], 0.3)                                        # in front of the camera
        self.assertFalse(world.in_view(np.array([[5.0, 400.0]])))
        self.assertFalse(world.in_view(np.array([[600.0, 955.0]])))

    def test_noise_makes_the_measurements_wrong_by_about_what_was_asked(self):
        made = world.session(np.random.default_rng(10), stations=40, pixel_noise=0.0, robot_rotation=0.5, robot_translation=0.001)
        off = [world.errors(g, made["Z"] @ se3.inverse(c) @ se3.inverse(made["X"])) for g, c in zip(made["gripper"], made["camera"])]
        self.assertAlmostEqual(np.mean([o[0] for o in off]), 0.5 * 1.6, delta=0.25)        # three axes of 0.5 degrees: about 0.8 in all
        self.assertAlmostEqual(np.mean([o[1] for o in off]), 1.6, delta=0.5)


class Study(unittest.TestCase):
    def test_one_session_scores_every_method(self):
        row = run_study.one(0, stations=6)
        self.assertEqual(set(row), set(solve.METHODS) | {"Park-Martin, refined on the pixels", "pixel error left", "spread of the rotation axes"})
        self.assertTrue(all(len(value) == 2 for value in row.values()))

    def test_summary_takes_medians(self):
        rows = [{"m": (1.0, 10.0)}, {"m": (2.0, 20.0)}, {"m": (9.0, 90.0)}]
        out = run_study.summary(rows)["m"]
        self.assertEqual((out["rotation_deg"], out["translation_mm"], out["smallest"], out["largest"]), (2.0, 20.0, 1.0, 9.0))


if __name__ == "__main__":
    unittest.main()
