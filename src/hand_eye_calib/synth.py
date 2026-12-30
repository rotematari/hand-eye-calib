"""Synthetic samples: board corners projected straight through a pinhole camera (no rendering), with pixel and FK noise.

Used by the solver tests and the mock dry run.
"""
import numpy as np

from . import geometry as g
from .board import BoardConfig, make_board
from .config import SolveConfig
from .detect import pose_from_corners
from .solve import Sample


def make_samples(T_base_cam, T_flange_board, flange_poses, board: BoardConfig, K, size_wh, noise_px, fk_noise_m,
                 fk_noise_rad, rng) -> list[Sample]:
    """One Sample per flange pose whose board is in view and passes the PnP checks.

    Corners get Gaussian pixel noise (noise_px per axis); the recorded flange pose gets Gaussian translation
    (fk_noise_m per axis) and rotation-vector (fk_noise_rad per axis) noise, standing in for FK error.
    """
    obj = make_board(board).getChessboardCorners()
    w, h = size_wh
    T_cam_base = g.inv(T_base_cam)
    out = []
    for T_bf in flange_poses:
        T_cb = T_cam_base @ T_bf @ T_flange_board
        p = obj @ T_cb[:3, :3].T + T_cb[:3, 3]
        q = p @ K.T
        uv = q[:, :2] / q[:, 2:3] + rng.normal(0.0, noise_px, (len(obj), 2))
        ok = (p[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        view = pose_from_corners(np.flatnonzero(ok), uv[ok], board, K, SolveConfig(), log=lambda *a: None)
        if view is None:
            continue
        noise = g.from_rvec(rng.normal(0.0, fk_noise_rad, 3), rng.normal(0.0, fk_noise_m, 3))
        out.append(Sample(T_bf @ noise, view))
    return out
