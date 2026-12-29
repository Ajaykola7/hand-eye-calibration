"""Rotations and rigid motions: the few operations hand-eye calibration needs.

A rigid motion is a 4 x 4 matrix [[R, t], [0, 1]]. A rotation is also written as a rotation vector: its axis times
its angle in radians.
"""

from __future__ import annotations

import numpy as np


def skew(v):
    """The matrix that takes the cross product with v."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def exp(vector):
    """The rotation matrix of a rotation vector (Rodrigues' formula)."""
    vector = np.asarray(vector, float)
    angle = np.linalg.norm(vector)
    K = skew(vector)
    if angle < 1e-9:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(angle) / angle * K + (1 - np.cos(angle)) / angle ** 2 * K @ K


def log(R):
    """The rotation vector of a rotation matrix, with its angle between 0 and pi."""
    cosine = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cosine)
    lopsided = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-7:
        return lopsided / 2
    if np.pi - angle < 1e-5:                                   # near a half turn the lopsided part vanishes: take the axis from R + I
        column = (R + np.eye(3))[:, np.argmax(np.diag(R))]
        axis = column / np.linalg.norm(column)
        return angle * axis * (1.0 if axis @ lopsided >= 0 else -1.0)
    return angle * lopsided / (2 * np.sin(angle))


def motion(R, t):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return out


def inverse(T):
    return motion(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def from_vector(six):
    """A rigid motion from six numbers: a rotation vector and a translation."""
    return motion(exp(six[:3]), six[3:])


def to_vector(T):
    return np.concatenate([log(T[:3, :3]), T[:3, 3]])


def nearest_rotation(M):
    """The rotation matrix closest to M (which may be a noisy or scaled rotation)."""
    u, _, vt = np.linalg.svd(M)
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def angle_between(R1, R2):
    """The angle, in degrees, of the rotation that takes R1 to R2."""
    return float(np.degrees(np.linalg.norm(log(R1.T @ R2))))


def random_rotation(rng, largest=np.pi):
    """A rotation about a uniformly random axis by an angle up to `largest`."""
    axis = rng.normal(size=3)
    return exp(axis / np.linalg.norm(axis) * rng.uniform(0, largest))
