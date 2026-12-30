"""Rigid transforms (4x4, metres) and camera matrices. Rotations through scipy's Rotation."""
import numpy as np
from scipy.spatial.transform import Rotation  # noqa: F401  (re-exported for callers and tests)


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t, float).ravel()
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def from_rvec(rvec, tvec):
    return make_T(Rotation.from_rotvec(np.asarray(rvec, float).ravel()).as_matrix(), tvec)


def to_rvec(T):
    return Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy()


def angle_deg(R):
    """Rotation angle of R in degrees."""
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


def K_from(calib):
    """3x3 camera matrix from rectified intrinsics (zed2i ZedCalibration: fx, fy, cx, cy). Distortion is zero."""
    return np.array([[calib.fx, 0.0, calib.cx], [0.0, calib.fy, calib.cy], [0.0, 0.0, 1.0]])
