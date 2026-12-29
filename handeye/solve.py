"""Where is the camera on the gripper?

The robot reports the gripper's pose in its base frame, G_i, and the camera reports the pose of a fixed target in
its own frame, C_i. The camera's pose on the gripper, X, is the same at every station, and so is the target's pose
in the base, so G_i X C_i is constant. Between two stations that gives the classic equation A X = X B, with
A = G_j^-1 G_i and B = C_j C_i^-1.

Three closed-form solutions for the rotation are here, one least-squares solution for the translation that all of
them share, and a refinement that goes back to the pixels.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import se3


def relative(gripper, camera):
    """The motions A and B between every two stations."""
    A, B = [], []
    for i, j in itertools.combinations(range(len(gripper)), 2):
        A.append(se3.inverse(gripper[j]) @ gripper[i])
        B.append(camera[j] @ se3.inverse(camera[i]))
    return A, B


def translation(A, B, R):
    """With the rotation known, (R_A - I) t = R t_B - t_A for every motion: solved together by least squares."""
    left = np.vstack([a[:3, :3] - np.eye(3) for a in A])
    right = np.concatenate([R @ b[:3, 3] - a[:3, 3] for a, b in zip(A, B)])
    return np.linalg.lstsq(left, right, rcond=None)[0]


def tsai(A, B):
    """Tsai and Lenz (1989). A rotation by angle theta about axis n is written P = 2 sin(theta / 2) n. Because
    P_A = R_X P_B, the vector g = tan(theta_X / 2) n_X satisfies (P_A + P_B) x g = P_B - P_A: three linear
    equations per motion."""
    def half(R):
        vector = se3.log(R)
        angle = np.linalg.norm(vector)
        return 2 * np.sin(angle / 2) * vector / angle if angle > 1e-12 else vector
    pa, pb = [half(a[:3, :3]) for a in A], [half(b[:3, :3]) for b in B]
    left = np.vstack([se3.skew(a + b) for a, b in zip(pa, pb)])
    right = np.concatenate([b - a for a, b in zip(pa, pb)])
    g = np.linalg.lstsq(left, right, rcond=None)[0]
    R = se3.exp(2 * np.arctan(np.linalg.norm(g)) * g / max(np.linalg.norm(g), 1e-12))
    return se3.motion(R, translation(A, B, R))


def park(A, B):
    """Park and Martin (1994). The rotation vectors satisfy alpha_i = R_X beta_i, so R_X is the rotation that best
    carries the betas onto the alphas. With M = sum beta alpha' that is (M'M)^-1/2 M' in the paper; it is computed
    here from the singular vectors of M, which is the same rotation and does not break down when every motion
    turns about the same axis."""
    M = sum(np.outer(se3.log(b[:3, :3]), se3.log(a[:3, :3])) for a, b in zip(A, B))
    u, _, vt = np.linalg.svd(M)
    R = vt.T @ np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
    return se3.motion(R, translation(A, B, R))


def kronecker(A, B):
    """Andreff et al. (2001), the rotation part: R_A R_X - R_X R_B = 0 is linear in the nine entries of R_X. The
    entries are the direction every motion's equations agree is zero, made into a proper rotation afterwards."""
    left = np.vstack([np.kron(np.eye(3), a[:3, :3]) - np.kron(b[:3, :3].T, np.eye(3)) for a, b in zip(A, B)])
    entries = np.linalg.svd(left)[2][-1].reshape(3, 3, order="F")
    R = se3.nearest_rotation(entries * np.sign(np.linalg.det(entries)))
    return se3.motion(R, translation(A, B, R))


METHODS = {"Tsai-Lenz": tsai, "Park-Martin": park, "Kronecker": kronecker}


def axes_spread(A):
    """How far the motions are from all turning about one axis: 0 when they all do, towards 1 when their axes point
    every way. It is the second singular value of the stacked unit axes over the first."""
    axes = np.array([se3.log(a[:3, :3]) for a in A])
    size = np.linalg.norm(axes, axis=1)
    axes = axes[size > 1e-6] / size[size > 1e-6, None]
    if len(axes) < 2:
        return 0.0
    values = np.linalg.svd(axes, compute_uv=False)
    return float(values[1] / values[0])


def calibrate(gripper, camera, method="Park-Martin", strict=True):
    """The camera's pose on the gripper from the gripper's poses in the base and the target's poses in the camera.

    If every motion turns about nearly the same axis, the camera's position along that axis cannot be found from
    the data at all. With `strict` that is refused; without it an answer is returned that should not be trusted.
    """
    if len(gripper) != len(camera) or len(gripper) < 3:
        raise ValueError("at least three stations are needed, with one camera pose for each gripper pose")
    A, B = relative(gripper, camera)
    if strict and axes_spread(A) < 0.2:
        raise ValueError("the robot turned about (nearly) one axis only: tilt the camera about a second axis as well")
    return METHODS[method](A, B)


def target_in_base(gripper, camera, X):
    """The fixed target's pose in the base, averaged over the stations."""
    each = [g @ X @ c for g, c in zip(gripper, camera)]
    return se3.motion(se3.nearest_rotation(sum(e[:3, :3] for e in each)), np.mean([e[:3, 3] for e in each], axis=0))


def project(K, T, points):
    """Pixels of 3-D points (n, 3) given in the target's frame, for a camera in which the target has pose T."""
    seen = points @ T[:3, :3].T + T[:3, 3]
    return seen[:, :2] / seen[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def pixel_errors(X, Z, gripper, pixels, K, points):
    """What the camera saw minus what it should have seen, in pixels, for a camera at X and a target at Z."""
    return np.concatenate([(pixels[i] - project(K, se3.inverse(gripper[i] @ X) @ Z, points)).ravel() for i in range(len(gripper))])


def refine(X, Z, gripper, pixels, K, points, steps=30):
    """Polish X (and the target's pose Z) by making the target's points land where the camera actually saw them.

    The closed forms work on poses that were themselves estimated from the pixels, and treat all their errors as
    alike. This goes back to the pixels: Levenberg-Marquardt on the twelve numbers of X and Z, with slopes taken
    by small differences. Returns X, Z and the root-mean-square pixel error.
    """
    def errors(change):
        return pixel_errors(se3.from_vector(change[:6]) @ X, se3.from_vector(change[6:]) @ Z, gripper, pixels, K, points)

    damping = 1e-3
    current = errors(np.zeros(12))
    for _ in range(steps):
        slopes = np.column_stack([(errors(np.eye(12)[k] * 1e-6) - current) / 1e-6 for k in range(12)])
        normal, pull = slopes.T @ slopes, -slopes.T @ current
        improved = False
        for _ in range(8):
            change = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), pull)
            trial = errors(change)
            if trial @ trial < current @ current:
                X, Z = se3.from_vector(change[:6]) @ X, se3.from_vector(change[6:]) @ Z
                gain = 1 - (trial @ trial) / (current @ current)
                current, damping, improved = errors(np.zeros(12)), damping / 3, True
                break
            damping *= 4
        if not improved or gain < 1e-10:
            break
    return X, Z, float(np.sqrt(np.mean(current ** 2)))
